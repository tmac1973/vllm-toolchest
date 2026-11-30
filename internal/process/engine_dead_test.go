package process

import (
	"io"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmac1973/vllm-toolchest/internal/testutil"
)

// The lines vLLM printed on compute when the turbo decode path faulted under
// eight concurrent streams. The APIServer pid stayed alive after them, and
// every chat request got a 500 while the status still said "running".
const engineDeathLog = `(EngineCore_DP0 pid=812) :0:rocdevice.cpp            :3020: 2241370113 us:  Callback: Queue 0x7f2c40000000 aborting with error : HSA_STATUS_ERROR_MEMORY_FAULT: Agent attempted to access an inaccessible address. code: 0x2b
(EngineCore_DP0 pid=812) ERROR 11-29 14:02:11 [core.py:1351] EngineCore encountered a fatal error.
(APIServer pid=640) ERROR 11-29 14:02:11 [async_llm.py:724] AsyncLLM output_handler failed.
(APIServer pid=640) vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue. See stack trace (above) for the root cause.
(APIServer pid=640) INFO:     10.0.0.5:51234 - "POST /v1/chat/completions HTTP/1.1" 500 Internal Server Error
`

// running puts a harness straight into the state a finished start leaves.
func running(m *Manager) {
	m.mu.Lock()
	m.state = StateRunning
	m.mu.Unlock()
}

func TestAnEngineThatDiesUnderARunningServerIsNotRunning(t *testing.T) {
	var healthy atomic.Bool
	healthy.Store(true)
	m := readyHarness(t, &healthy, time.Hour)
	running(m)

	m.streamOutput(io.NopCloser(strings.NewReader(engineDeathLog)), m.run)

	st := m.GetStatus()
	if st.State != StateFailed {
		t.Fatalf("state = %s after the engine core died, want %s", st.State, StateFailed)
	}
	if !st.State.Live() {
		t.Error("a failed engine whose process is up is not live, so Stop would refuse it")
	}
	// The first line seen is the root cause; the Python errors are its echo.
	if !strings.HasPrefix(st.Error, "GPU memory fault: ") || !strings.Contains(st.Error, "HSA_STATUS_ERROR_MEMORY_FAULT") {
		t.Errorf("error = %q, want the GPU fault as the reason", st.Error)
	}
	if !strings.Contains(st.Notice, "every request to it fails") {
		t.Errorf("notice = %q, want it to say requests fail", st.Notice)
	}
	if st.Uptime == "" {
		t.Error("no uptime reported for a failed engine whose process is still up")
	}
}

// vLLM's own /health turns to 503 once the engine is dead. That catches a
// death whose lines were never printed, or were printed in a form the log
// match does not know.
func TestAHealthCheckThatTurnsMarksTheEngineFailed(t *testing.T) {
	var healthy atomic.Bool
	healthy.Store(true)
	m := readyHarness(t, &healthy, time.Hour)
	m.livenessInterval = 20 * time.Millisecond
	running(m)

	done := make(chan struct{})
	go func() { m.watchHealth(m.run); close(done) }()

	// Healthy checks leave it alone.
	time.Sleep(100 * time.Millisecond)
	if st := m.GetStatus().State; st != StateRunning {
		t.Fatalf("state = %s while /health answers 200", st)
	}

	healthy.Store(false)
	testutil.Eventually(t, 2*time.Second, becomes(m, StateFailed), "never marked failed: %v", status{m})
	if e := m.GetStatus().Error; !strings.Contains(e, "/health returned 503") {
		t.Errorf("error = %q, want the health answer as the reason", e)
	}
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Error("the health watch did not end once the engine was marked failed")
	}
}

// The watch hands over from the start: once waitForReady sees the engine up,
// the same goroutine goes on to watch it.
func TestTheReadyWatchReportsTheEngineCameUp(t *testing.T) {
	var healthy atomic.Bool
	healthy.Store(true)
	m := readyHarness(t, &healthy, time.Hour)
	if !m.waitForReady(m.run) {
		t.Fatalf("waitForReady reported a healthy start as not up: %v", status{m})
	}

	m2 := readyHarness(t, &healthy, time.Hour)
	running(m2) // the log said so first
	if !m2.waitForReady(m2.run) {
		t.Fatalf("waitForReady reported a start the log saw come up as not up: %v", status{m2})
	}

	m3 := readyHarness(t, &healthy, time.Hour)
	m3.mu.Lock()
	m3.state = StateStopped
	m3.mu.Unlock()
	if m3.waitForReady(m3.run) {
		t.Error("waitForReady reported a stopped run as up")
	}
}

// A start that dies has its own report, StartFailed. It must not be called a
// running engine that died.
func TestADeadEngineLineDuringAStartIsNotAFailedRun(t *testing.T) {
	var healthy atomic.Bool
	m := readyHarness(t, &healthy, time.Hour)

	m.streamOutput(io.NopCloser(strings.NewReader(engineDeathLog)), m.run)

	if st := m.GetStatus(); st.State != StateStarting {
		t.Errorf("state = %s, want %s: only a running engine can die this way", st.State, StateStarting)
	}
}

// When the process does go, the state is error whatever its exit status, and
// the reason the engine died is kept: it says more than "exit status 1".
func TestAFailedEngineThatExitsKeepsItsReason(t *testing.T) {
	m := fakeServer(t, `
echo "INFO: Application startup complete."
sleep 0.3
echo "(APIServer pid=1) vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue."
sleep 0.3
exit 0
`)
	if err := m.Start("org/model", "/nowhere", nil, nil); err != nil {
		t.Fatal(err)
	}
	testutil.Eventually(t, 3*time.Second, becomes(m, StateFailed), "never marked failed: %v", status{m})
	testutil.Eventually(t, 3*time.Second, becomes(m, StateError), "never marked error after exit: %v", status{m})
	if e := m.GetStatus().Error; !strings.Contains(e, "engine core died") {
		t.Errorf("error = %q, want the engine death kept as the reason", e)
	}
}

// The operator's way out: Stop must take a failed engine and free its GPUs.
func TestStopClearsAFailedEngine(t *testing.T) {
	m := fakeServer(t, `
echo "INFO: Application startup complete."
echo "(EngineCore_DP0 pid=2) Memory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f. Reason: Unknown."
exec sleep 30
`)
	if err := m.Start("org/model", "/nowhere", nil, nil); err != nil {
		t.Fatal(err)
	}
	testutil.Eventually(t, 3*time.Second, becomes(m, StateFailed), "never marked failed: %v", status{m})
	pid := startedPID(t, m)

	if err := m.Start("org/other", "/nowhere", nil, nil); err == nil {
		t.Error("Start launched over a failed engine that still holds the GPUs")
	}
	if err := m.Stop(); err != nil {
		t.Fatalf("Stop on a failed engine: %v", err)
	}
	if st := m.GetStatus().State; st != StateStopped {
		t.Errorf("state = %s after Stop, want %s", st, StateStopped)
	}
	if processAlive(pid) {
		t.Error("the failed engine's process survived Stop")
	}
}
