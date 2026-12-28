"""Genesis adapter. The explicit backend request never falls back to CPU."""

import os

import genesis as gs
import numpy as np
import torch
from compare import require, timed
from models import DT, ITERATIONS, SUBSTEPS, cart_starts, gait_targets


def init(args):
    backend = (
        gs.cpu
        if args.engine == "genesis-cpu"
        else getattr(gs, "amdgpu" if torch.version.hip else "cuda")
    )
    if backend == gs.cpu:
        torch.set_num_threads(args.threads)
    gs.init(
        backend=backend,
        precision="32",
        seed=100,
        performance_mode=args.performance,
        logging_level="warning",
    )
    require(gs.backend == backend, "unexpected Genesis backend")
    if backend != gs.cpu:
        require(gs.device.type == "cuda" and torch.cuda.is_available(), "unexpected Torch backend")


def sync():
    if gs.device.type == "cuda":
        torch.cuda.synchronize(gs.device)


def host(x):
    return x.detach().cpu().numpy().copy()


def measure(c):
    collision = c.name not in ("arm", "cart", "stabilize")
    sim = gs.options.SimOptions(dt=DT, substeps=SUBSTEPS, gravity=(0, 0, -9.81))
    rigid = gs.options.RigidOptions(
        integrator=gs.integrator.Euler,
        constraint_solver=gs.constraint_solver.Newton,
        iterations=ITERATIONS,
        ls_iterations=20,
        tolerance=1e-8,
        ls_tolerance=0.01,
        friction_cone=gs.friction_cone.elliptic if collision else gs.friction_cone.pyramidal,
        impratio=1.0,
        enable_mujoco_compatibility=True,
        constraint_timeconst=0.01,
        enable_collision=collision,
        enable_self_collision=True,
        use_hibernation=False,
        sparse_solve=False,
    )
    scene = gs.Scene(
        sim_options=sim,
        rigid_options=rigid,
        show_viewer=False,
        profiling_options=gs.options.ProfilingOptions(show_FPS=False),
    )
    try:
        entity = scene.add_entity(gs.morphs.MJCF(file=str(c.xml), visualization=False, align=False))
        scene.build(n_envs=c.n)
        m = c.model
        joints = {j.name: j for j in entity.joints}
        links = {link.name: link.idx_local for link in entity.links}
        require(entity.n_qs == m.nq and entity.n_dofs == m.nv, "joint count mismatch")
        qorder = [i for j in range(m.njnt) for i in joints[m.joint(j).name].qs_idx_local]
        vorder = [i for j in range(m.njnt) for i in joints[m.joint(j).name].dofs_idx_local]
        border = [links[m.body(j).name] for j in range(1, m.nbody)]
        masses = host(entity.get_links_mass()).reshape(-1, entity.n_links)[:, border]
        require(np.allclose(masses, m.body_mass[1:], rtol=1e-5), "imported link masses differ")
        for getter, truth in [
            (entity.get_dofs_damping, m.dof_damping),
            (entity.get_dofs_armature, m.dof_armature),
        ]:
            actual = host(getter()).reshape(-1, m.nv)[:, vorder]
            require(np.allclose(actual, truth, atol=1e-7), f"{getter.__name__} differs: {actual[0]}")

        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(x), device=gs.device, dtype=dtype)

        initial = tensor(c.initial[:, np.argsort(qorder)])
        controls = tensor(c.controls).unbind(0)
        indices = tensor([vorder[i] for i in c.dofs], torch.int32)
        if c.controlled:
            low, high = entity.get_dofs_force_range()
            for limit, sign in [(low, -1.0), (high, 1.0)]:
                actual = host(limit).reshape(-1, m.nv)[:, vorder][:, c.dofs]
                require(np.allclose(actual, sign * m.actuator_gear[:, 0]), "force range mismatch")
        if c.closed:
            require(
                qorder == list(range(m.nq)) and vorder == list(range(m.nv)), "unexpected joint order"
            )
            if c.gait:
                controls = tensor(gait_targets(c.steps)).unbind(0)
                kp = tensor([24, 14] * 4)
                kd = tensor([0.5625, 0.15625] * 4)
            else:
                v0 = tensor(cart_starts(c.n)[:, 2:])
            scores = torch.empty(c.n, device=gs.device)
            falls = torch.empty(c.n, device=gs.device, dtype=torch.bool)

        def read():
            return host(entity.get_qpos())[:, qorder]

        def start():
            scene.reset()
            entity.set_qpos(initial, zero_velocity=True)
            if c.feedback:
                entity.set_dofs_velocity(v0)
            if c.closed:
                scores.zero_()
                falls.zero_()
            sync()

        def run(capture=False):
            trace = []
            if capture:
                trace.append(read()[: c.k])
            if c.gait:
                q, vv = entity.get_qpos(), entity.get_dofs_velocity()
            elif c.feedback:
                x, a = entity.get_qpos().T
                v, w = entity.get_dofs_velocity().T
            for ctrl in controls:
                if c.gait:
                    action = torch.clamp((kp * (ctrl - q[:, 7:]) - kd * vv[:, 6:]) / 8, -1, 1)
                    entity.control_dofs_force(8 * action, indices)
                elif c.feedback:
                    action = torch.tanh(0.35 * x + 4.6 * a + 1.25 * v + 2 * w)
                    entity.control_dofs_force((10 * action)[:, None], indices)
                elif c.controlled:
                    entity.control_dofs_force(ctrl, indices)
                scene.step(update_visualizer=False)
                if c.gait:
                    q, vv = entity.get_qpos(), entity.get_dofs_velocity()
                    y, z = q[:, 1:3].T
                    scores.add_(
                        1 - vv[:, 0] - (z - 0.56) ** 2 - y * y - 0.001 * (action * action).sum(1)
                    )
                    falls.logical_or_(z < 0.28)
                elif c.feedback:
                    x, a = entity.get_qpos().T
                    v, w = entity.get_dofs_velocity().T
                    scores.add_(1 - (x * x + a * a + 0.01 * (v * v + w * w) + 0.001 * action * action))
                    falls.logical_or_((torch.abs(x) > 2.4) | (torch.abs(a) > np.pi / 15))
                if capture:
                    trace.append(read()[: c.k])
            sync()
            return trace

        start()
        require(np.allclose(read(), c.initial, atol=1e-6), "incorrect Genesis reset")
        if c.feedback:
            require(torch.allclose(entity.get_dofs_velocity(), v0), "incorrect Genesis velocities")
        wall, _ = timed(c, start, run)
        details = {}
        if c.closed:
            details.update(
                mean_return=float(host(scores).mean(dtype=np.float64)), terminals=int(host(falls).sum())
            )
            require(details["terminals"] == 0, "Genesis feedback terminated")
        q = read()
        require(
            np.isfinite(q).all() and np.isfinite(host(entity.get_dofs_velocity())).all(),
            "Genesis nonfinite end state",
        )
        start()
        trace = np.stack(run(True))
        replay_gap = float(np.max(np.abs(q[: c.k] - trace[-1])))
        poses = c.cartesian(trace)
        # Verify that the common Cartesian projection agrees with Genesis's
        # own link frames, including for MJCF trees that were reordered.
        # MJCF compatibility leaves derived link poses at the beginning of
        # the last substep. Refresh them from the integrated coordinates.
        scene.rigid_solver.refresh_forward_kinematics(None)
        direct = host(entity.get_links_pos())[: c.k, border, :]
        position_gap = float(np.max(np.abs(direct - poses[-1, ..., :3])))
        quat = host(entity.get_links_quat())[: c.k, border, :]
        angle_gap = float(np.max(1 - np.abs((quat * poses[-1, ..., 3:]).sum(-1))))
        require(
            position_gap < 1e-4 and angle_gap < 1e-5,
            f"link-frame mismatch, position {position_gap}, orientation {angle_gap}",
        )
        return c.record(
            wall,
            poses,
            version=gs.__version__,
            torch=torch.__version__,
            backend=gs.backend.name,
            device=torch.cuda.get_device_name(0) if gs.device.type == "cuda" else "cpu",
            precision=32,
            performance=c.args.performance,
            hip=torch.version.hip,
            ndarray=bool(gs.use_ndarray),
            zerocopy=bool(gs.use_zerocopy),
            qorder=qorder,
            masses=masses[0].tolist(),
            dofs=vorder,
            link_order=border,
            max_replay_error=replay_gap,
            cartesian_check=position_gap,
            quat_check=angle_gap,
            cpu_threads=os.getenv("QD_NUM_THREADS"),
            **details,
        )
    finally:
        scene.destroy()
