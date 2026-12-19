// Shared by the app and the benchmark page: notice when WebGPU has stopped answering.
//
// The worker marks its progress messages while WebGPU is being tried (`gpu`: 'self-test' while
// automatic mode checks whether the GPU can be used, 'run' while the network runs on it). A WebGPU
// call that never returns raises no error and cannot be interrupted inside the worker, so the page
// keeps time: if no further message follows a marked one within the limit, `onStall` is called
// and the page replaces the worker.
//
// Limits: the self-test is one small convolution, including the first shader compilation; the run
// limit is per step without any progress (the largest single step is the trunk on the whole
// volume, again with first-time shader compilation). ?gpuwait=<seconds> overrides both.
const asked = Number(new URLSearchParams(location.search).get('gpuwait'));
export const GPU_WAIT = asked > 0 ? { 'self-test': asked, run: asked } : { 'self-test': 30, run: 90 };

export function gpuWatch(onStall) {
  let timer = null;
  const clear = () => { clearTimeout(timer); timer = null; };
  return {
    /** Call with every message from the worker. */
    seen(msg) {
      clear();
      if (msg.type !== 'progress' || !msg.gpu) return;
      const phase = msg.gpu, seconds = GPU_WAIT[phase] ?? GPU_WAIT.run;
      timer = setTimeout(() => { timer = null; onStall({ phase, seconds, text: stallText(phase, seconds) }); }, seconds * 1000);
    },
    clear,
  };
}

/** The note written into results: distinct from "could not compile" and other WebGPU errors. */
export const stallText = (phase, seconds) =>
  `WebGPU did not respond within ${seconds} s ${phase === 'self-test' ? 'in the self-test' : 'while running the network'}; WebAssembly was used instead`;
export const stallError = (phase, seconds) =>
  `WebGPU did not respond within ${seconds} s ${phase === 'self-test' ? 'in the self-test' : 'while running the network'} on this device. Choose "Automatic" or "CPU (WebAssembly)" instead.`;
