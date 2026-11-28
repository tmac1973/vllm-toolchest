package api

import (
	"bufio"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/tmac1973/vllm-toolchest/internal/benchmark"
	"github.com/tmac1973/vllm-toolchest/internal/process"
)

// The Live Performance panel reads the engine's own request timers.
//
// It used to time requests from the proxy, which could only see the ones that
// were not streaming and came through this server's port, and could only
// divide completion tokens by the whole request's wall time -- so a long
// prompt made generation look slow, and prefill could not be reported at all.
//
// The figures in vLLM's log are no better for this. "Avg prompt throughput"
// is tokens ingested during the last logging interval divided by the length
// of that interval: a throughput, and zero for any interval in which no new
// prompt arrived, which is every interval spent generating. A long think
// reads as a prefill speed of nothing.
//
// vLLM does time each phase of each request, and publishes the totals as
// Prometheus histograms when the request finishes:
//
//	request_prefill_time_seconds        time in prefill
//	request_prefill_kv_computed_tokens  prompt tokens actually computed
//	request_decode_time_seconds         time in decode
//	request_generation_tokens           tokens generated
//
// Tokens over seconds, between two scrapes, is the speed of the requests that
// finished in between -- every request, streaming or not, whichever port it
// arrived on -- with queueing and idle time in neither figure.

// engineCounters is the running totals and live gauges one scrape reads.
type engineCounters struct {
	requests       float64
	promptTokens   float64
	prefillSeconds float64
	genTokens      float64
	decodeSeconds  float64

	// Prompt-cache totals: submittedPromptTokens is request_prompt_tokens_sum
	// (aligned with request completion when sawComputed is true); prefixCache*
	// come from vllm:prefix_cache_{hits,queries}_total and tell us both when
	// automatic prefix caching is active and how to compute hit rate on older
	// builds that predate request_prefill_kv_computed_tokens.
	submittedPromptTokens float64
	sawComputed           bool
	sawSubmitted          bool
	prefixCacheQueries    float64
	prefixCacheHits       float64
	sawPrefixCache        bool
	extPrefixCacheQueries float64

	// kvCacheUsage is vllm:kv_cache_usage_perc (0–1 fraction of the KV block
	// pool currently occupied), averaged across engine labels if more than one.
	kvCacheUsage    float64
	hasKVCacheUsage bool
}

// liveEngineMetrics is the latest point-in-time gauge snapshot from the
// running engine, keyed by PID so a stopped or restarted engine never shows
// stale readings.
type liveEngineMetrics struct {
	pid          int
	kvCacheUsage float64
	hasKVCache   bool
}

// engineTimingInterval is how often the engine is scraped. The panel
// refreshes every ten seconds, so this keeps it at most one refresh behind.
const engineTimingInterval = 5 * time.Second

// parseEngineCounters reads the totals and live gauges out of a Prometheus
// exposition. ok is false when the engine does not publish the phase timers
// at all (live gauges like kvCacheUsage may still be populated).
//
// Values are summed across label sets: there is one engine and one model, but
// nothing here depends on that.
func parseEngineCounters(r io.Reader) (engineCounters, bool) {
	var c engineCounters
	var sawTimers bool
	var kvSum, gpuCacheSum float64
	var kvCount, gpuCacheCount int

	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "vllm:") {
			continue
		}
		name, value, ok := splitMetricLine(line)
		if !ok {
			continue
		}
		switch name {
		case "vllm:request_prefill_time_seconds_count":
			c.requests += value
			sawTimers = true
		case "vllm:request_prefill_time_seconds_sum":
			c.prefillSeconds += value
		case "vllm:request_decode_time_seconds_sum":
			c.decodeSeconds += value
		case "vllm:request_generation_tokens_sum":
			c.genTokens += value
		case "vllm:request_prefill_kv_computed_tokens_sum":
			c.promptTokens += value
			c.sawComputed = true
		case "vllm:request_prompt_tokens_sum":
			c.submittedPromptTokens += value
			c.sawSubmitted = true
		case "vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries":
			c.prefixCacheQueries += value
			c.sawPrefixCache = true
		case "vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits":
			c.prefixCacheHits += value
			c.sawPrefixCache = true
		case "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_queries":
			c.extPrefixCacheQueries += value
		case "vllm:kv_cache_usage_perc":
			kvSum += value
			kvCount++
		case "vllm:gpu_cache_usage_perc":
			gpuCacheSum += value
			gpuCacheCount++
		}
	}
	// An engine from before the computed-token histogram only says how long
	// the prompts were, cached prefix included. Better than nothing, and
	// exact whenever prefix caching is off.
	if !c.sawComputed {
		c.promptTokens = c.submittedPromptTokens
	}
	switch {
	case kvCount > 0:
		c.kvCacheUsage = clampUnit(kvSum / float64(kvCount))
		c.hasKVCacheUsage = true
	case gpuCacheCount > 0:
		c.kvCacheUsage = clampUnit(gpuCacheSum / float64(gpuCacheCount))
		c.hasKVCacheUsage = true
	}
	return c, sawTimers
}

func clampUnit(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// splitMetricLine takes `name{labels} value` apart.
func splitMetricLine(line string) (string, float64, bool) {
	sp := strings.LastIndexByte(line, ' ')
	if sp < 0 {
		return "", 0, false
	}
	value, err := strconv.ParseFloat(line[sp+1:], 64)
	if err != nil {
		return "", 0, false
	}
	name := line[:sp]
	if brace := strings.IndexByte(name, '{'); brace >= 0 {
		name = name[:brace]
	}
	return name, value, true
}

// engineTimingWatch remembers the last scrape, so the next one can be turned
// into what happened in between.
type engineTimingWatch struct {
	pid  int
	last engineCounters
}

// observe turns a scrape into a sample of the requests that finished since
// the previous one, or reports false when none did.
//
// The engine's counters start at zero with its process, so a scrape from a
// process not seen before is measured against zero rather than discarded:
// otherwise every request that finished before the first scrape after a start
// would be lost.
func (w *engineTimingWatch) observe(pid int, now engineCounters) (benchmark.TimingSample, bool) {
	if pid != w.pid || now.requests < w.last.requests {
		w.pid = pid
		w.last = engineCounters{}
	}
	prev := w.last
	w.last = now

	requests := int(now.requests - prev.requests + 0.5)
	if requests <= 0 {
		return benchmark.TimingSample{}, false
	}

	promptTokens := int(now.promptTokens - prev.promptTokens + 0.5)
	cacheTokens, cachePromptTokens := cacheDelta(prev, now)

	return benchmark.TimingSample{
		Requests:          requests,
		PromptTokens:      promptTokens,
		PromptSeconds:     now.prefillSeconds - prev.prefillSeconds,
		GenTokens:         int(now.genTokens - prev.genTokens + 0.5),
		GenSeconds:        now.decodeSeconds - prev.decodeSeconds,
		CacheTokens:       cacheTokens,
		CachePromptTokens: cachePromptTokens,
	}, true
}

// cacheDelta works out how many prompt tokens came from the prefix cache and
// how many prompt tokens were evaluated against it between two scrapes.
//
// When the engine publishes both request_prompt_tokens_sum and
// request_prefill_kv_computed_tokens_sum, their difference aligns 1:1 with the
// requests that just finished (and captures external KV cache hits too). When
// vllm:prefix_cache_queries_total is also present and stays at zero, prefix
// caching is off for this run, so we return (0, 0) to render a dash rather than
// a misleading 0%. Older engines without the computed-token histogram fall back
// to vllm:prefix_cache_{hits,queries}_total directly.
func cacheDelta(prev, now engineCounters) (cached, total int) {
	dQueries := now.prefixCacheQueries - prev.prefixCacheQueries
	dExtQueries := now.extPrefixCacheQueries - prev.extPrefixCacheQueries

	if now.sawComputed && now.sawSubmitted {
		dSubmitted := now.submittedPromptTokens - prev.submittedPromptTokens
		dComputed := now.promptTokens - prev.promptTokens
		if dSubmitted <= 0 {
			return 0, 0
		}
		dCached := dSubmitted - dComputed
		if dCached < 0 {
			dCached = 0
		}
		if dCached > dSubmitted {
			dCached = dSubmitted
		}
		// If the engine reports prefix_cache_queries_total and none were
		// made (nor any external cache queries or cached tokens), APC is off.
		if now.sawPrefixCache && dQueries <= 0 && dExtQueries <= 0 && dCached <= 0 {
			return 0, 0
		}
		return int(dCached + 0.5), int(dSubmitted + 0.5)
	}

	if now.sawPrefixCache && dQueries > 0 {
		dHits := now.prefixCacheHits - prev.prefixCacheHits
		if dHits < 0 {
			dHits = 0
		}
		if dHits > dQueries {
			dHits = dQueries
		}
		return int(dHits + 0.5), int(dQueries + 0.5)
	}
	return 0, 0
}

// pollEngineTimings scrapes the running engine once and records what it
// finds. A stopped engine, or one that does not answer, is simply skipped.
func (s *Server) pollEngineTimings(client *http.Client, watch *engineTimingWatch) {
	st := s.process.GetStatus()
	if st.State != process.StateRunning {
		s.clearLiveEngineMetrics()
		return
	}
	resp, err := client.Get(s.vllmBaseURL() + "/metrics")
	if err != nil {
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return
	}
	counters, ok := parseEngineCounters(resp.Body)
	s.setLiveEngineMetrics(st.PID, counters)
	if !ok {
		return
	}
	sample, ok := watch.observe(st.PID, counters)
	if !ok {
		return
	}
	sample.ModelID = st.ModelID
	s.bench.AddTiming(sample)
}

func (s *Server) setLiveEngineMetrics(pid int, c engineCounters) {
	s.liveMetricsMu.Lock()
	if c.hasKVCacheUsage {
		s.liveMetrics = liveEngineMetrics{
			pid:          pid,
			kvCacheUsage: c.kvCacheUsage,
			hasKVCache:   true,
		}
	} else if s.liveMetrics.pid != pid {
		s.liveMetrics = liveEngineMetrics{pid: pid}
	}
	s.liveMetricsMu.Unlock()
}

func (s *Server) clearLiveEngineMetrics() {
	s.liveMetricsMu.Lock()
	s.liveMetrics = liveEngineMetrics{}
	s.liveMetricsMu.Unlock()
}

// liveKVCache returns the latest KV-cache occupancy fraction (0–1) reported by
// the given engine PID, or false if none has been observed for it.
func (s *Server) liveKVCache(pid int) (float64, bool) {
	if pid == 0 {
		return 0, false
	}
	s.liveMetricsMu.RLock()
	defer s.liveMetricsMu.RUnlock()
	if s.liveMetrics.pid != pid || !s.liveMetrics.hasKVCache {
		return 0, false
	}
	return s.liveMetrics.kvCacheUsage, true
}

// watchEngineTimings feeds the Live Performance panel for as long as the
// server runs.
func (s *Server) watchEngineTimings() {
	client := &http.Client{Timeout: 5 * time.Second}
	watch := &engineTimingWatch{}
	ticker := time.NewTicker(engineTimingInterval)
	defer ticker.Stop()
	for range ticker.C {
		s.pollEngineTimings(client, watch)
	}
}
