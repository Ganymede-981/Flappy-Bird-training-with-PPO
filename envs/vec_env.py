import multiprocessing as mp
import platform
import numpy as np

def worker(remote, parent_remote, env_fn):
    parent_remote.close()
    env = env_fn()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            obs, r, term, trunc, info = env.step(data)
            done = term or trunc
            if done:
                obs, _ = env.reset()
            remote.send((obs, r, done, info))
        elif cmd == "reset":
            obs, _ = env.reset()
            remote.send(obs)
        elif cmd == "close":
            env.close()
            break

class SubprocVecEnv:
    def __init__(self, env_fns):
        n = len(env_fns)

        start_method = "fork" if platform.system() == "Linux" else "spawn"
        ctx = mp.get_context(start_method)

        self.n = n
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in env_fns])
        self.ps = []
        for wr, remote, fn in zip(self.work_remotes, self.remotes, env_fns):
            p = ctx.Process(target=worker, args=(wr, remote, fn), daemon=True)
            p.start()
            self.ps.append(p)
            wr.close()

    def reset(self) -> np.ndarray:
        for r in self.remotes:
            r.send(("reset", None))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", int(a)))
        results = [r.recv() for r in self.remotes]
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.array(rews), np.array(dones), list(infos)

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.ps:
            p.join()
