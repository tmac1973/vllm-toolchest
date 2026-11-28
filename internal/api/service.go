package api

import (
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"time"

	"github.com/tmac1973/vllm-toolchest/internal/models"
	"github.com/tmac1973/vllm-toolchest/internal/process"
)

// statusEngine names the inference engine in GET /api/service/status.
// llama-toolchest serves the same management API, so this is how a client
// such as Haruspex tells the two apart. Keep it a short lowercase constant.
const statusEngine = "vllm"

func (s *Server) handleServiceStatus(w http.ResponseWriter, r *http.Request) {
	status := s.process.GetStatus()

	var kvUsage *float64
	if status.State == process.StateRunning {
		if u, ok := s.liveKVCache(status.PID); ok {
			kvUsage = &u
		}
	}

	if !isHTMX(r) {
		respondJSON(w, struct {
			Engine       string   `json:"engine"`
			KVCacheUsage *float64 `json:"kv_cache_usage,omitempty"`
			process.Status
		}{statusEngine, kvUsage, status})
		return
	}

	view := serviceStatusView{
		Status:  status,
		Settled: status.State != process.StateStarting && status.State != process.StateStopping,
	}
	if kvUsage != nil {
		view.HasKVCache = true
		view.KVCachePercent = int(math.Round(*kvUsage * 100))
	}
	respondHTML(w)
	s.renderPartial(w, "service_status", view)
}

// serviceStatusView is the status card's data.
type serviceStatusView struct {
	process.Status
	// Settled reports that the process has stopped moving between
	// states, which is when the leftover start/stop message is cleared.
	Settled bool
	// HasKVCache is true once vLLM's kv_cache_usage_perc gauge has been read
	// for the running process.
	HasKVCache     bool
	KVCachePercent int
}

func (s *Server) handleServiceStart(w http.ResponseWriter, r *http.Request) {
	if s.refuseWhileBorrowed(w, r) {
		return
	}
	var req struct {
		ModelID string `json:"model_id"`
	}

	isJSON, ok := s.readBody(w, r, &req)
	if !ok {
		return
	}
	if !isJSON {
		req.ModelID = r.FormValue("model_id")
	}

	// The Server page posts its picker's value; anything else (a script, the
	// auto-start path) gets the model the picker last saved.
	if req.ModelID == "" {
		req.ModelID = s.cfg.ActiveModel
	}
	if req.ModelID == "" {
		http.Error(w, "no model selected — pick one on the Server page", http.StatusBadRequest)
		return
	}

	m, ok := s.registry.Get(req.ModelID)
	if !ok {
		http.Error(w, "model not found", http.StatusNotFound)
		return
	}

	if err := s.startModel(m); err != nil {
		if isHTMX(r) {
			respondHTML(w)
			s.renderPartial(w, "error_message", fmt.Sprintf("Failed to start: %s", err))
			return
		}
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}

	if isHTMX(r) {
		respondHTML(w)
		s.renderPartial(w, "notice", fmt.Sprintf("Starting vLLM with %s...", m.DisplayName))
		return
	}
	respondJSON(w, map[string]string{"status": "starting"})
}

func (s *Server) handleServiceStop(w http.ResponseWriter, r *http.Request) {
	if s.refuseWhileBorrowed(w, r) {
		return
	}
	if err := s.process.Stop(); err != nil {
		if isHTMX(r) {
			respondHTML(w)
			s.renderPartial(w, "error_message", err.Error())
			return
		}
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}

	if isHTMX(r) {
		respondHTML(w)
		s.renderPartial(w, "plain_message", "vLLM stopped.")
		return
	}
	respondJSON(w, map[string]string{"status": "stopped"})
}

func (s *Server) handleServiceRestart(w http.ResponseWriter, r *http.Request) {
	if s.refuseWhileBorrowed(w, r) {
		return
	}
	status := s.process.GetStatus()
	if status.ModelID == "" {
		http.Error(w, "no model was running", http.StatusBadRequest)
		return
	}

	m, ok := s.registry.Get(status.ModelID)
	if !ok {
		http.Error(w, "model not found", http.StatusNotFound)
		return
	}

	modelPath := process.ResolveModelPath(m.LocalPath)
	startCfg := m.StartConfig()
	args := process.BuildArgs(startCfg)
	env := s.launchEnv(m)

	// Before the running engine is stopped for it, not after.
	err := s.launchBlocker(m)
	if err == nil {
		err = s.process.Restart(m.ID, modelPath, args, env)
	}
	if err != nil {
		if isHTMX(r) {
			respondHTML(w)
			s.renderPartial(w, "error_message", err.Error())
			return
		}
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	// Restart does not go through startModel, so it needs the watch of its
	// own. A restart is in fact the more interesting one to capture: it is
	// what follows a config change.
	s.watchForMeasurement(m.ID)

	if isHTMX(r) {
		respondHTML(w)
		s.renderPartial(w, "notice", "Restarting vLLM...")
		return
	}
	respondJSON(w, map[string]string{"status": "restarting"})
}

func (s *Server) handleClearServiceLogs(w http.ResponseWriter, r *http.Request) {
	s.process.ClearLogs()
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleServiceLogs(w http.ResponseWriter, r *http.Request) {
	lines := s.process.RecentLogs(5000)

	if !isHTMX(r) {
		respondJSON(w, lines)
		return
	}

	respondHTML(w)
	if len(lines) == 0 {
		fmt.Fprint(w, "No logs yet.")
		return
	}
	for _, line := range lines {
		fmt.Fprintf(w, "%s\n", line)
	}
}

func (s *Server) handleServiceLogStream(w http.ResponseWriter, r *http.Request) {
	ch := s.process.SubscribeLogs()
	defer s.process.UnsubscribeLogs(ch)

	sse, err := NewSSEWriter(w)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	for {
		select {
		case line, ok := <-ch:
			if !ok {
				return
			}
			sse.SendLine(line)
		case <-r.Context().Done():
			return
		}
	}
}

func (s *Server) handleServiceHealth(w http.ResponseWriter, r *http.Request) {
	status := s.process.GetStatus()
	respondJSON(w, map[string]any{
		"vllm_state": status.State,
		"model":      status.ModelID,
		"healthy":    status.State == process.StateRunning,
	})
}

// startModel launches one registry model. Shared by the Server page's Start
// button and the auto-start path so the two cannot drift into launching the
// same model two different ways.
func (s *Server) startModel(m *models.Model) error {
	if err := s.launchBlocker(m); err != nil {
		return err
	}
	err := s.process.Start(
		m.ID,
		process.ResolveModelPath(m.LocalPath),
		process.BuildArgs(m.StartConfig()),
		s.launchEnv(m),
	)
	if err == nil {
		s.watchForMeasurement(m.ID)
	}
	return err
}

// measurementWatchLimit bounds the watch. The startup timeout is generous by
// design -- a 125B MoE cold start has measured over nine minutes -- and this
// only has to outlast it, not police it.
const measurementWatchLimit = 45 * time.Minute

// watchForMeasurement records what the engine reports, once this start
// succeeds.
//
// It polls rather than subscribing because the manager offers no transition
// signal, and it copies EnsureModelLoaded's shape deliberately: two ways of
// deciding a start has succeeded would eventually disagree about one.
//
// Not called from the benchmark path, and that is the point of it being a
// separate call rather than something buried in the process manager. A sweep
// serves one model at several context lengths and batch sizes in succession,
// so persisting from there would record figures under a configuration nobody
// chose and let the last step of the sweep win.
func (s *Server) watchForMeasurement(modelID string) {
	go func() {
		ticker := time.NewTicker(2 * time.Second)
		defer ticker.Stop()
		deadline := time.After(measurementWatchLimit)

		for {
			st := s.process.GetStatus()
			switch {
			case st.ModelID != modelID:
				// Something else was started underneath us; that start has a
				// watcher of its own.
				return
			case st.State == process.StateRunning:
				s.recordMeasurement(modelID)
				return
			case st.State == process.StateError, st.State == process.StateStopped:
				return
			}

			select {
			case <-deadline:
				return
			case <-ticker.C:
			}
		}
	}()
}

// engineIdentity is which vLLM this container is running, for deciding whether
// a stored measurement still describes it.
//
// The variant is stamped into the image, so it is known even with nothing
// running -- which is the case that matters, because the window where a stale
// measurement is most misleading is after a rebuild and before the first
// start. The version is only knowable once an engine has printed its banner.
func (s *Server) engineIdentity() models.EngineIdentity {
	id := models.EngineIdentity{Variant: s.vllmEnv.Variant}
	if s.process != nil {
		id.Version = s.process.Measured().EngineVersion
	}
	return id
}

// recordMeasurement copies what the engine said into the registry, against the
// configuration it was said about.
func (s *Server) recordMeasurement(modelID string) {
	m, ok := s.registry.Get(modelID)
	if !ok {
		return
	}

	run := models.RunMeasurement{
		At:            time.Now().UTC(),
		TP:            m.VLLMConfig.TensorParallelSize,
		ContextTokens: m.VLLMConfig.MaxModelLen,
		Fingerprint:   models.MeasurementFingerprint(m),
		ImageVariant:  s.vllmEnv.Variant,
		Engine:        s.process.Measured(),
	}
	if run.TP < 1 {
		run.TP = 1
	}
	if run.ContextTokens <= 0 {
		run.ContextTokens = m.HFConfig.MaxPositionEmbeddings
	}

	// A start can reach running without having printed everything -- the
	// figures arrive across the load, and a resumed watch can miss the early
	// ones. Storing a partial set would put a confident number on screen that
	// no single run produced, which is the habit this replaced.
	if err := s.registry.SetMeasurement(modelID, run); err != nil {
		slog.Debug("no usable measurement from this start", "model", modelID, "error", err)
		return
	}
	slog.Info("recorded engine measurements",
		"model", modelID,
		"weights_per_rank_gb", run.Engine.WeightsPerRankGB,
		"kv_bytes_per_token", run.KVBytesPerToken())
}

// AutoStart launches the active model if the setting is on, for the container
// startup path. It reports problems to the log and returns rather than
// retrying: the UI is already listening by the time this runs, so a failure
// here leaves an operator able to look at the log and press Start, which is
// better than a boot loop.
func (s *Server) AutoStart() {
	if !s.cfg.AutoStart {
		return
	}
	id := s.cfg.ActiveModel
	if id == "" {
		slog.Warn("auto-start is on but no model is active; nothing to start")
		return
	}
	m, ok := s.registry.Get(id)
	if !ok {
		slog.Warn("auto-start model is not in the registry", "model", id)
		return
	}
	slog.Info("auto-starting vLLM", "model", m.ID)
	if err := s.startModel(m); err != nil {
		slog.Error("auto-start failed", "model", m.ID, "error", err)
	}
}

// Shutdown stops what holds the GPUs, for the container stop path: vLLM is
// stopped through the same SIGTERM, grace,
// SIGKILL sequence as the Stop button. Without it the server only died when
// the container's init exited and the kernel killed everything left in the
// namespace, with no chance to tear down cleanly.
//
// It returns once vLLM's process group is gone or Stop gives up on it, at most
// the manager's stop grace plus its kill wait. The container's stop timeout
// has to leave room for that.
func (s *Server) Shutdown() {
	st := s.process.GetStatus().State
	if st != process.StateRunning && st != process.StateStarting {
		return
	}
	slog.Info("stopping vLLM for shutdown", "model", s.process.GetStatus().ModelID)
	if err := s.process.Stop(); err != nil {
		slog.Warn("stopping vLLM for shutdown", "error", err)
	}
}
