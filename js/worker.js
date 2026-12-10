// A real busy loop. The page terminates the worker to release the core.
onmessage = () => { let x = 0; for (;;) { x = (Math.imul(x, 1103515245) + 12345) & 0x7fffffff; } };
