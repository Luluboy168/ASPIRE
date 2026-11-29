# insert_tubes v08 = v07 + choose target holes among tube-sized holes only:
# v00: grasp each lying tube near its cap (top-down / tilted), pitch it upright,
# align its cap-top over a free front-row rack hole, push it in while holding, release, home.
import math

TUBE_PROMPT = "test tube"
RACK_PROMPT = "test tube rack"
GRASP_FROM_CAP = 0.035      # grasp centre this far from the cap end along the tube axis
L6_TO_GRASP = 0.145         # link6 -> grasp centre along link6 +x (docs/robodojo.md)
STEP = 0.07                 # rad per tick for hand-built joint-linear trajectories

report = {"task": get_task_context().language, "log": []}


def log(msg):
    report["log"].append(msg)


def ticks():
    try:
        return int(get_task_context().metadata["episode_steps_used"])
    except Exception:
        return -1


def norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def mat2q(xa, ya, za):
    m00, m01, m02 = xa[0], ya[0], za[0]
    m10, m11, m12 = xa[1], ya[1], za[1]
    m20, m21, m22 = xa[2], ya[2], za[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    return norm(q)


def link6_pose(centre, xa, ya, za):
    p = (centre[0] - L6_TO_GRASP * xa[0], centre[1] - L6_TO_GRASP * xa[1], centre[2] - L6_TO_GRASP * xa[2])
    return Pose(p, mat2q(xa, ya, za), "world")


def solve(arm, pose, seed=None):
    st = get_robot_state()
    s = seed if seed is not None else [float(v) for v in st.joint_positions[arm]]
    r = solve_ik(pose, s, arm=arm, backend="curobo")
    if not r.ok:
        return None
    return [float(v) for v in r.joint_positions]


def move_joints_linear(arm, q1, grip, step=STEP):
    st = get_robot_state()
    q0 = [float(v) for v in st.joint_positions[arm]]
    d = max(abs(q1[j] - q0[j]) for j in range(len(q0)))
    n = max(2, int(math.ceil(d / step)))
    wps = [[q0[j] + (q1[j] - q0[j]) * k / n for j in range(len(q0))] for k in range(1, n + 1)]
    traj = Trajectory(wps, 0.04, st.joint_names[arm], "joint_linear", False, st, arm=arm,
                      gripper_positions=[grip] * n, embodiment=st.embodiment)
    return execute_trajectory(traj)


def ik_move(arm, pose, grip, step=STEP):
    q = solve(arm, pose)
    if q is None:
        return False
    move_joints_linear(arm, q, grip, step)
    return True


def pts_of(cand, cam="head"):
    pc = mask_to_point_cloud(cand, cam, target_frame="world")
    cols = None
    if pc.colors is not None:
        cols = [(float(c[0]), float(c[1]), float(c[2])) for c in pc.colors]
    return [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points], cols


def pct(vals, f):
    s = sorted(vals)
    return s[int(f * (len(s) - 1))]


# ---------------------------------------------------------------- perception (arms at home)
def find_tubes():
    seg = segment_text("head", TUBE_PROMPT)
    tubes = []
    for cand in (seg.segmentations[:8] if seg.ok else []):
        if float(cand.score) < 0.3:
            continue
        pts, cols = pts_of(cand)
        if len(pts) < 100 or cols is None:
            continue
        zs = [p[2] for p in pts]
        table_z = pct(zs, 0.02)
        # keep the lying tube's own points: drop anything (gripper, arm) higher than a tube
        keep = [k for k in range(len(pts)) if pts[k][2] < table_z + 0.045]
        if len(keep) < 100:
            continue
        pts = [pts[k] for k in keep]
        cols = [cols[k] for k in keep]
        top_z = pct([p[2] for p in pts], 0.98)
        if top_z - table_z < 0.02:
            continue
        n = float(len(pts))
        cx = sum(p[0] for p in pts) / n
        cy = sum(p[1] for p in pts) / n
        sxx = sum((p[0] - cx) ** 2 for p in pts) / n
        syy = sum((p[1] - cy) ** 2 for p in pts) / n
        sxy = sum((p[0] - cx) * (p[1] - cy) for p in pts) / n
        ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
        ux, uy = math.cos(ang), math.sin(ang)
        mx = max(max(c) for c in cols)
        sc = 255.0 if mx > 1.5 else 1.0
        orange = [k for k in range(len(pts)) if cols[k][0] / sc > 0.6 and cols[k][2] / sc < 0.55
                  and cols[k][0] - cols[k][2] > 0.25 * sc]
        if len(orange) < 5:
            continue
        op = sum((pts[k][0] - cx) * ux + (pts[k][1] - cy) * uy for k in orange) / len(orange)
        if op < 0:
            ux, uy = -ux, -uy
        proj = [(p[0] - cx) * ux + (p[1] - cy) * uy for p in pts]
        cap_end = pct(proj, 0.99)
        tip_end = pct(proj, 0.01)
        axis_z = 0.5 * (table_z + top_z)
        tubes.append({"c": (cx, cy), "cap": (ux, uy), "cap_end": cap_end, "len": cap_end - tip_end,
                      "axis_z": axis_z, "table_z": table_z, "score": float(cand.score)})
    return tubes


def find_rack():
    seg = segment_text("head", RACK_PROMPT)
    if not seg.ok or not seg.segmentations:
        return None
    pts, cols = pts_of(seg.segmentations[0])
    plate_z = pct([p[2] for p in pts], 0.98)
    plate = [p for p in pts if abs(p[2] - plate_z) < 0.006]
    return plate_z, plate


def find_holes(plate):
    cell = 0.0025
    x0 = min(p[0] for p in plate) - 0.005
    y0 = min(p[1] for p in plate) - 0.005
    nx = int((max(p[0] for p in plate) + 0.005 - x0) / cell) + 1
    ny = int((max(p[1] for p in plate) + 0.005 - y0) / cell) + 1
    occ = set()
    for p in plate:
        occ.add((int((p[0] - x0) / cell), int((p[1] - y0) / cell)))
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    R = 12
    cands = []
    for i in range(nx):
        for j in range(ny):
            if (i, j) in occ:
                continue
            best = None
            closed = True
            for d in dirs:
                hit = None
                for k in range(1, R + 1):
                    if (i + d[0] * k, j + d[1] * k) in occ:
                        hit = k * (1.414 if d[0] != 0 and d[1] != 0 else 1.0)
                        break
                if hit is None:
                    closed = False
                    break
                if best is None or hit < best:
                    best = hit
            if closed:
                cands.append((best * cell, x0 + (i + 0.5) * cell, y0 + (j + 0.5) * cell))
    cands = sorted(cands, reverse=True)
    holes = []
    for c in cands:
        if c[0] < 0.009:
            break
        if all(math.sqrt((c[1] - h[1]) ** 2 + (c[2] - h[2]) ** 2) > 0.02 for h in holes):
            holes.append(c)
    return holes


def refine_hole(hole, plate):
    r0, cx, cy = hole
    for it in range(3):
        ring = [p for p in plate if math.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2) < r0 + 0.0045]
        if len(ring) < 20:
            return hole
        n = float(len(ring)); sxx = syy = sxy = sx = sy = bx = by = b1 = 0.0
        for p in ring:
            w = p[0] * p[0] + p[1] * p[1]
            sxx += p[0] * p[0]; syy += p[1] * p[1]; sxy += p[0] * p[1]; sx += p[0]; sy += p[1]
            bx += p[0] * w; by += p[1] * w; b1 += w
        m = [[4 * sxx, 4 * sxy, 2 * sx], [4 * sxy, 4 * syy, 2 * sy], [2 * sx, 2 * sy, n]]
        v = [2 * bx, 2 * by, b1]

        def det3(a):
            return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                    + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
        d = det3(m)
        if abs(d) < 1e-18:
            return hole
        sol = [det3([[v[i] if j == k else m[i][j] for j in range(3)] for i in range(3)]) / d for k in range(3)]
        a, b, c = sol
        if c + a * a + b * b <= 0 or math.sqrt((a - hole[1]) ** 2 + (b - hole[2]) ** 2) > 0.006:
            return hole
        cx, cy, r0 = a, b, math.sqrt(c + a * a + b * b)
    return (r0, cx, cy)


def hx_key(h):
    return h[1]


def hy_key(h):
    return h[2]


def tx_key(t):
    return t["c"][0]


def choose_holes(holes, count):
    # rows: split along the rack's short axis (PCA of hole centres); use the row nearer the robot.
    n = float(len(holes))
    mx = sum(h[1] for h in holes) / n
    my = sum(h[2] for h in holes) / n
    sxx = sum((h[1] - mx) ** 2 for h in holes) / n
    syy = sum((h[2] - my) ** 2 for h in holes) / n
    sxy = sum((h[1] - mx) * (h[2] - my) for h in holes) / n
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    lx, ly = math.cos(ang), math.sin(ang)
    nxv, nyv = -ly, lx
    side = [(h[1] - mx) * nxv + (h[2] - my) * nyv for h in holes]
    rowa = [holes[k] for k in range(len(holes)) if side[k] < 0]
    rowb = [holes[k] for k in range(len(holes)) if side[k] >= 0]
    rows = sorted([(sum(h[2] for h in r) / len(r), r) for r in (rowa, rowb) if r])
    front = sorted(rows[0][1], key=hx_key)
    if len(front) >= 5:
        return [front[0], front[len(front) // 2], front[-1]]
    picked = []
    for h in sorted(holes, key=hy_key):
        if all(math.sqrt((h[1] - p[1]) ** 2 + (h[2] - p[2]) ** 2) > 0.06 for p in picked):
            picked.append(h)
    for h in sorted(holes, key=hy_key):
        if len(picked) >= count:
            break
        if h not in picked:
            picked.append(h)
    return sorted(picked[:count], key=hx_key)


def tube_top(exp_xy, z_min, max_d=0.05):
    seg = segment_text("head", TUBE_PROMPT)
    best = None
    for cand in (seg.segmentations[:8] if seg.ok else []):
        pc = mask_to_point_cloud(cand, "head", target_frame="world")
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points if float(p[2]) > z_min]
        if len(pts) < 15:
            continue
        ztop = sorted(p[2] for p in pts)[int(0.98 * (len(pts) - 1))]
        disk = [p for p in pts if p[2] > ztop - 0.004 and math.sqrt((p[0] - exp_xy[0]) ** 2 + (p[1] - exp_xy[1]) ** 2) < max_d]
        if len(disk) < 8:
            continue
        cx = sum(p[0] for p in disk) / len(disk); cy = sum(p[1] for p in disk) / len(disk)
        d = math.sqrt((cx - exp_xy[0]) ** 2 + (cy - exp_xy[1]) ** 2)
        if best is None or d < best[0]:
            best = (d, (cx, cy, ztop))
    return None if best is None else best[1]


# ---------------------------------------------------------------- one tube
UPX = (0.0, 1.0, 0.0)     # upright carry: approach horizontal, forward (+y)
UPY = (-1.0, 0.0, 0.0)
UPZ = (0.0, 0.0, 1.0)


def grasp_candidates(tube):
    c = (tube["cap"][0], tube["cap"][1], 0.0)
    nrm = cross((0.0, 0.0, 1.0), c)
    g = (tube["c"][0] + c[0] * (tube["cap_end"] - GRASP_FROM_CAP),
         tube["c"][1] + c[1] * (tube["cap_end"] - GRASP_FROM_CAP), tube["axis_z"])
    out = []
    for deg in (0, 25, -25, 45, -45):
        t = math.radians(deg)
        xa = norm((math.sin(t) * nrm[0], math.sin(t) * nrm[1], -math.cos(t)))
        ya = cross(c, xa)
        out.append((deg, g, xa, ya, c))
    return out

def sync_move(targets, grips, step):
    # targets: arm -> joint list; all listed arms move in the same ticks
    st = get_robot_state()
    q0 = {a: [float(v) for v in st.joint_positions[a]] for a in targets}
    d = max(max(abs(targets[a][j] - q0[a][j]) for j in range(6)) for a in targets)
    n = max(2, int(math.ceil(d / step)))
    pos = {}
    for a in targets:
        pos[a] = [[q0[a][j] + (targets[a][j] - q0[a][j]) * k / n for j in range(6)] for k in range(1, n + 1)]
    traj = SynchronizedTrajectory(pos, 0.04, {a: st.joint_names[a] for a in targets}, "joint_linear", False, st,
                                  gripper_positions={a: [grips[a]] * n for a in targets},
                                  embodiment=st.embodiment)
    return execute_trajectory(traj)


def plan_grasp(arm, tube):
    for deg, g, xa, ya, za in grasp_candidates(tube):
        pre = (g[0] - 0.08 * xa[0], g[1] - 0.08 * xa[1], g[2] - 0.08 * xa[2])
        qpre = solve(arm, link6_pose(pre, xa, ya, za), HOME[arm])
        if qpre is None:
            continue
        qg = solve(arm, link6_pose(g, xa, ya, za), qpre)
        if qg is None:
            continue
        return (deg, g, xa, ya, za, qpre, qg)
    return None


def carry_axes(arm):
    # side approach: the gripper comes from its own arm's side (x = +-world x, z up), so the
    # head camera sees the hanging tube body below the fingers and a tilt shows up in x.
    if arm == "primary":
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    return (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)


def tube_profile(exp_xy, z_lo, z_hi, max_d=0.04):
    seg = segment_text("head", TUBE_PROMPT)
    best = None
    for cand in (seg.segmentations[:8] if seg.ok else []):
        pc = mask_to_point_cloud(cand, "head", target_frame="world")
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]
        pts = [p for p in pts if z_lo < p[2] < z_hi and math.sqrt((p[0] - exp_xy[0]) ** 2 + (p[1] - exp_xy[1]) ** 2) < max_d]
        if len(pts) < 30:
            continue
        if best is None or len(pts) > len(best):
            best = pts
    return best


def held_tube_xy(exp_xy, plate_z, grasp_z):
    # x of the tube axis at plate height from a line fit through 8 mm slices (x is not biased by
    # the camera's viewpoint); y from the cap-top disk (the tube can only pivot about the finger
    # axis, world y, so its y does not change along the body).
    pts = tube_profile(exp_xy, plate_z + 0.003, grasp_z + 0.06)
    top = tube_top(exp_xy, grasp_z, 0.04)
    if pts is None or top is None:
        return None
    sl = []
    z = plate_z + 0.003
    while z < top[2]:
        if not (grasp_z - 0.022 < z + 0.004 < grasp_z + 0.016):
            s2 = [p for p in pts if z <= p[2] < z + 0.008]
            if len(s2) >= 6:
                sl.append((z + 0.004, sum(p[0] for p in s2) / len(s2)))
        z += 0.008
    if len(sl) < 3:
        return None
    n = float(len(sl))
    mz = sum(q[0] for q in sl) / n
    mx = sum(q[1] for q in sl) / n
    szz = sum((q[0] - mz) ** 2 for q in sl)
    if szz < 1e-8:
        return None
    slope = sum((q[0] - mz) * (q[1] - mx) for q in sl) / szz
    return (mx + slope * (plate_z - mz), top[1], slope, len(sl), top[0])


def do_tube(arm, tube, hole, plate_z, chosen, park):
    rec = {"arm": arm, "hole": [round(v, 4) for v in hole], "t0": ticks()}
    report["tubes"].append(rec)
    deg, g, xa, ya, za, qpre, qg = chosen
    rec["tilt"] = deg
    if park is not None:
        sync_move({arm: qpre, park: HOME[park]}, {arm: 1.0, park: 1.0}, 0.09)
    else:
        move_joints_linear(arm, qpre, 1.0, 0.09)
    move_joints_linear(arm, qg, 1.0, 0.04)
    close_gripper(arm=arm)
    rec["t_grasp"] = ticks()
    rec["grip_closed"] = round(float(get_robot_state().gripper_positions[arm]), 3)
    below = TUBE_LEN - GRASP_FROM_CAP      # grasp centre -> tip
    carry_z = plate_z + 0.04 + below
    cx_, cy_, cz_ = carry_axes(arm)
    ik_move(arm, link6_pose((g[0], g[1], g[2] + 0.06), xa, ya, za), 0.0, 0.05)
    hx, hy = hole[1], hole[2]
    # arrive 7 cm above the carry height so the hanging tip clears the rack's edge on the way,
    # then come straight down over the hole
    if not ik_move(arm, link6_pose((hx, hy, carry_z + 0.07), cx_, cy_, cz_), 0.0, 0.06):
        rec["fail"] = "carry_ik"
        return False
    ik_move(arm, link6_pose((hx, hy, carry_z), cx_, cy_, cz_), 0.0, 0.04)
    rec["t_carry"] = ticks()
    tx, ty = hx, hy
    slope = 0.0
    for corr in range(3):
        m = held_tube_xy((tx, ty), plate_z, carry_z)
        if m is None:
            rec["meas%d" % corr] = None
            break
        slope = m[2]
        ex, ey = hx - m[0], hy - m[1]
        rec["meas%d" % corr] = [round(ex, 4), round(ey, 4), round(m[2], 3), m[3], round(hx - m[4], 4)]
        if math.sqrt(ex * ex + ey * ey) < 0.0012:
            break
        tx, ty = tx + ex, ty + ey
        ik_move(arm, link6_pose((tx, ty, carry_z), cx_, cy_, cz_), 0.0, 0.03)
    if abs(slope) > 0.6:
        slope = 0.0
    # the tube may hang tilted in the x-z plane (pivot about the finger axis): move along the
    # measured tube axis (dx/dz = slope) so the tip, already over the hole centre, goes straight in
    def along(z):
        return (tx + slope * (z - carry_z), ty, z)
    ik_move(arm, link6_pose(along(plate_z + 0.010 + below), cx_, cy_, cz_), 0.0, 0.04)
    ik_move(arm, link6_pose(along(plate_z - 0.050 + below), cx_, cy_, cz_), 0.0, 0.025)
    set_gripper(1.0, arm=arm)
    ik_move(arm, link6_pose(along(carry_z), cx_, cy_, cz_), 1.0, 0.06)
    seat = tube_top((hx, hy), plate_z + 0.01, 0.03)
    rec["seat"] = None if seat is None else [round(v, 4) for v in seat]
    rec["t1"] = ticks()
    return True


# ---------------------------------------------------------------- main
report["tubes"] = []
st0 = get_robot_state()
HOME = {a: [float(v) for v in st0.joint_positions[a]] for a in st0.arms}
tubes = find_tubes()
report["found_tubes"] = [{"c": [round(v, 3) for v in t["c"]], "cap": [round(v, 3) for v in t["cap"]],
                          "len": round(t["len"], 4)} for t in tubes]
rk = find_rack()
if rk is None or not tubes:
    raise ValueError("perception failed: tubes %d rack %s" % (len(tubes), rk is not None))
TUBE_LEN = max(0.10, min(0.125, max(t["len"] for t in tubes)))   # all tubes alike; longest view
report["tube_len"] = round(TUBE_LEN, 4)
plate_z, plate = rk
holes = [refine_hole(h, plate) for h in find_holes(plate)]
report["plate_z"] = round(plate_z, 4)
report["holes"] = [[round(v, 4) for v in h] for h in holes]
if len(holes) < len(tubes):
    raise ValueError("found only %d holes" % len(holes))
tubes = sorted(tubes, key=tx_key)[:3]
# only the tube-sized holes: the plate also has small holes (fitted radius ~12 mm vs ~18 mm)
rmax = max(h[0] for h in holes)
big = [h for h in holes if h[0] >= 0.8 * rmax]
report["n_big"] = len(big)
targets = choose_holes(big if len(big) >= len(tubes) else holes, len(tubes))
report["targets"] = [[round(v, 4) for v in h] for h in targets]

# arm per tube by side; fall back to the other arm when no grasp IK
jobs = []
for k in range(len(tubes)):
    t = tubes[k]
    pref = "primary" if t["c"][0] < 0 else "secondary"
    other = "secondary" if pref == "primary" else "primary"
    ch = plan_grasp(pref, t)
    arm = pref
    if ch is None:
        ch = plan_grasp(other, t)
        arm = other
    if ch is None:
        report["tubes"].append({"fail": "grasp_ik", "c": [round(v, 3) for v in t["c"]]})
        continue
    jobs.append((arm, t, targets[k], ch))
# primary jobs left-to-right, then secondary jobs right-to-left
# each arm fills its holes from the rack centre outward, so it never reaches over a seated tube
pj = [j for j in jobs if j[0] == "primary"]
sj = [j for j in jobs if j[0] == "secondary"]
order = list(reversed(pj)) + sj
prev = None
for arm, t, h, ch in order:
    park = prev if (prev is not None and prev != arm) else None
    if prev == arm:
        # re-solve the grasp from the current configuration (the plan was seeded from home)
        ch2 = plan_grasp(arm, t)
        if ch2 is not None:
            ch = ch2
    do_tube(arm, t, h, plate_z, ch, park)
    prev = arm
sync_move(HOME, {"primary": 1.0, "secondary": 1.0}, 0.09)
go_home()
report["t_end"] = ticks()
result = report
