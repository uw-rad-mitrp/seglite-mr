// Shared by the app and the benchmark page: what the processing thread is doing while it gets
// ready, for how long, and when to stop waiting.
//
// The thread announces each start-up step before it begins (`startup` on a progress message).
// A step that hangs raises no error, so the page keeps time: `tick` is called once a second with
// the step and the seconds it has taken so far, and `onStall` if one step takes longer than the
// limit. The limit is per step, not for the whole start-up, because the steps include downloads
// (the runtime is 29 MB, the model 17 MB) that are slow on a slow connection but do finish.
// ?startwait=<seconds> changes it.
const asked = Number(new URLSearchParams(location.search).get('startwait'));
export const START_WAIT = asked > 0 ? asked : 45;

export function startWatch({ tick, onStall }) {
  let step = 'starting the processing thread', since = performance.now(), begun = since, timer = null;
  const steps = [];                                    // steps seen, with the time each was announced
  const stop = () => { clearInterval(timer); timer = null; };
  timer = setInterval(() => {
    const s = Math.round((performance.now() - since) / 1000);
    if (s >= START_WAIT) { stop(); onStall({ step, seconds: s, total_seconds: Math.round((performance.now() - begun) / 1000), steps }); return; }
    tick(step, s);
  }, 1000);
  return {
    /** Call with every message from the thread until it is ready. */
    seen(msg) {
      if (msg.type === 'progress' && msg.startup) { step = msg.startup; since = performance.now(); steps.push({ step, at_ms: Math.round(since - begun) }); }
    },
    stop,
    get step() { return step; },
  };
}
export const startError = (stall) =>
  `The model was not ready: the step "${stall.step}" did not finish within ${stall.seconds} s. Reload the page to try again; if the page is served with a certificate this device does not trust, install the certificate authority (see DEVELOPMENT.md).`;
