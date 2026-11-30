package api

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"time"

	"github.com/tmac1973/vllm-toolchest/internal/benchmark"
	"github.com/tmac1973/vllm-toolchest/internal/models"
	"github.com/tmac1973/vllm-toolchest/internal/monitor"
	"github.com/tmac1973/vllm-toolchest/internal/process"
)

// jobEnv adapts *Server to benchmark.JobEnv. Created once at server
// construction and handed to the benchmark.Service so it can drive vLLM
// process swaps and inject registry/monitor state into runs.
type jobEnv struct {
	s *Server
}

func newJobEnv(s *Server) *jobEnv { return &jobEnv{s: s} }

// ResolveModel returns registry data for a model.
func (e *jobEnv) ResolveModel(modelID string) (benchmark.ModelInfo, error) {
	m, ok := e.s.registry.Get(modelID)
	if !ok {
		return benchmark.ModelInfo{}, fmt.Errorf("model not registered: %s", modelID)
	}
	return benchmark.ModelInfo{
		HFRepoID:    m.ID,
		Quant:       m.Quantization.Method,
		SizeGB:      models.BytesToGB(m.TotalSizeBytes),
		DisplayName: displayNameOf(m),
		// ServedName is discovered lazily because vLLM may not be running
		// at the time ResolveModel is called. The job runner calls
		// EnsureModelLoaded first; we re-resolve the served name here so
		// the value is current.
		ServedName: e.resolveServedName(m),
		Config:     e.s.configSnapshotFromModel(m),
	}, nil
}

// resolveServedName tries /v1/models first and falls back to the resolved
// filesystem path. The path-form is what vLLM reports unless the user
// passed --served-model-name (we don't expose that yet).
func (e *jobEnv) resolveServedName(m *models.Model) string {
	if name, err := e.s.discoverServedName(m.ID); err == nil {
		return name
	}
	return process.ResolveModelPath(m.LocalPath)
}

// CurrentLoadedModel returns the HF repo id of the model vLLM is serving,
// or "" when nothing is loaded.
func (e *jobEnv) CurrentLoadedModel() string {
	st := e.s.process.GetStatus()
	if st.State != process.StateRunning && st.State != process.StateStarting {
		return ""
	}
	return st.ModelID
}

// EnsureModelLoaded restarts vLLM with the target model+config if it
// isn't already serving it. Polls the manager's state until Running or
// the context is cancelled (or the manager goes to Error).
func (e *jobEnv) EnsureModelLoaded(ctx context.Context, modelID string, cfg benchmark.ConfigSnapshot) error {
	m, ok := e.s.registry.Get(modelID)
	if !ok {
		return fmt.Errorf("model not registered: %s", modelID)
	}
	modelPath := process.ResolveModelPath(m.LocalPath)

	startCfg := vllmStartConfigFor(m, cfg)
	args := process.BuildArgs(startCfg)
	env := e.s.launchEnv(m)

	// Already serving this model with these exact arguments: nothing to do.
	//
	// The comparison has to include the arguments. Every sweep axis is an
	// engine-launch parameter, so a sweep serves one model several times over
	// with different flags — and a check on the model id alone reports the
	// second and every later configuration as already loaded. The job then
	// measures them all against whatever the first one started, and records
	// each run with the configuration it asked for rather than the one it got.
	// That is worse than a crash: the numbers look fine and are attributed to
	// settings that were never in effect.
	if st := e.s.process.GetStatus(); st.State == process.StateRunning &&
		st.ModelID == modelID && slices.Equal(st.Args, args) {
		return nil
	}

	// A job's cell carries its own speculative config, which may differ from
	// the model's saved one, so that is the one checked.
	if m.IsDraft() {
		return e.s.launchBlocker(m)
	}
	if err := missingDraft(startCfg.SpeculativeConfig); err != nil {
		return err
	}

	// Restart handles the stop-if-running case for us.
	if err := e.s.process.Restart(modelID, modelPath, args, env); err != nil {
		return fmt.Errorf("restart vLLM: %w", err)
	}

	// Poll for readiness; the manager's waitForReady goroutine flips the
	// state to Running when /health responds. We re-check every 2s.
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	for {
		st := e.s.process.GetStatus()
		switch st.State {
		case process.StateRunning:
			return nil
		case process.StateError:
			return fmt.Errorf("vLLM entered error state: %s", st.Error)
		case process.StateFailed:
			return fmt.Errorf("vLLM's engine core died after it started: %s", st.Error)
		case process.StateStopped:
			return errors.New("vLLM stopped before becoming ready")
		case process.StateStarting:
			// An interactive start waits for as long as the process lives,
			// because somebody is watching it. A job is unattended, and one
			// cell that never comes up would otherwise hold the whole queue;
			// the startup timeout is still the bound here, as it was when
			// passing it put the manager in its error state.
			if st.StartFailed {
				return errors.New("vLLM reported that the engine failed to start; see the server log")
			}
			if st.Overdue {
				return errors.New("vLLM did not become ready within the startup timeout")
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

// vllmStartConfigFor builds the process-level start config from a model
// and the benchmark ConfigSnapshot (which carries overrides applied at
// the job level). Fields not in the snapshot fall through from the
// model's saved VLLMConfig.
func vllmStartConfigFor(m *models.Model, snap benchmark.ConfigSnapshot) process.VLLMStartConfig {
	v := m.VLLMConfig
	// snap fields win when set; treat zero values as "use saved".
	maxLen := v.MaxModelLen
	if snap.MaxModelLen > 0 {
		maxLen = snap.MaxModelLen
	}
	tp := v.TensorParallelSize
	if snap.TensorParallelSize > 0 {
		tp = snap.TensorParallelSize
	}
	gmu := v.GPUMemoryUtilization
	if snap.GPUMemoryUtilization > 0 {
		gmu = snap.GPUMemoryUtilization
	}
	kv := v.KVCacheDtype
	if snap.KVCacheDtype != "" {
		kv = snap.KVCacheDtype
	}
	dt := v.Dtype
	if snap.Dtype != "" {
		dt = snap.Dtype
	}
	eager := v.EnforceEager
	if snap.EnforceEager {
		eager = true
	}
	// max_num_seqs is a sweep axis, and was once missing here: every cell of
	// such a sweep launched at the model's saved value while its run recorded
	// the swept one, and the comparison showed a difference never measured.
	maxSeqs := v.MaxNumSeqs
	if snap.MaxNumSeqs > 0 {
		maxSeqs = snap.MaxNumSeqs
	}
	// Start from the model's own config so every flag it was configured with
	// survives — including the served name — then apply the fields this job's
	// snapshot overrides.
	cfg := m.StartConfig()
	cfg.Dtype = dt
	cfg.MaxModelLen = maxLen
	cfg.TensorParallelSize = tp
	cfg.GPUMemoryUtilization = gmu
	cfg.EnforceEager = eager
	cfg.KVCacheDtype = kv
	cfg.MaxNumSeqs = maxSeqs
	return cfg
}

// CurrentMetrics returns the latest GPU snapshot for the benchmark store.
func (e *jobEnv) CurrentMetrics() monitor.Metrics {
	return e.s.monitor.Current()
}

// VLLMAPIKey returns the key the running engine requires on /v1.
func (e *jobEnv) VLLMAPIKey() string {
	return e.s.process.EngineAPIKey()
}

// VLLMURL returns the base URL the runner targets.
func (e *jobEnv) VLLMURL() string {
	return e.s.vllmBaseURL()
}

// HFToken returns the HuggingFace token from config (empty when unset).
func (e *jobEnv) HFToken() string {
	return e.s.cfg.HFToken
}

// HFCacheDir returns the persistent tokenizer cache path forwarded to
// llama-benchy as HF_HOME.
func (e *jobEnv) HFCacheDir() string {
	return filepath.Join(e.s.cfg.DataDir, "cache", "huggingface")
}

// VLLMVersion is the engine's own banner, captured on the way up. Still
// best-effort -- "" when nothing has started in this container yet -- which
// lets the run save without failing.
func (e *jobEnv) VLLMVersion() string {
	if e.s == nil || e.s.process == nil {
		return ""
	}
	return e.s.process.Measured().EngineVersion
}
