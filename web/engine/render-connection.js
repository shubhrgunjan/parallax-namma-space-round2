// A remote renderer is optional. A failed handshake, a stalled frame, a broken
// socket or a decode error must hand control back to the local renderer once.
export function renderConnection({ url, onFrame, onFailure, timeout = 10000, Socket = WebSocket }) {
  let socket, timer, stopped = false, busy = false;
  const arm = () => { clearTimeout(timer); timer = setTimeout(() => fail("Thor did not respond in time"), timeout); };
  const fail = (reason) => {
    if (stopped) return;
    dispose();
    onFailure(reason);
  };
  const dispose = () => {
    stopped = true;
    clearTimeout(timer);
    socket?.close();
  };
  const state = {
    send(camera) {
      if (stopped || busy || socket?.readyState !== 1) return false;
      try {
        busy = true; arm();
        socket.send(JSON.stringify(camera));
        return true;
      } catch { fail("Thor connection failed"); return false; }
    },
    dispose,
  };
  arm();
  try {
    socket = new Socket(url);
    socket.binaryType = "blob";
    socket.onmessage = async (event) => {
      if (stopped) return;
      try {
        await onFrame(event.data);
        if (stopped) return;
        clearTimeout(timer); busy = false;
      } catch { fail("Thor returned an unreadable frame"); }
    };
    socket.onerror = () => fail("Thor is unavailable");
    socket.onclose = () => fail("Thor disconnected");
  } catch { fail("Could not connect to Thor"); }
  return state;
}
