import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def Henon_map(a, b, c, d, state):
    x, y, z, w = state
    if max(abs(x), abs(y), abs(z), abs(w)) > 1e5 or np.isnan(x):
        return np.array([np.nan, np.nan, np.nan, np.nan])
    next_x = -a - x**2 - b*y + c*z - d*w
    return np.array([next_x, x, y, z])

def Jacobian(b, c, d, x):
    return np.array([[-2*x, -b, c, -d], [1,0,0,0], [0,1,0,0], [0,0,1,0]])

def Iterations(map_func, args, state0, count_steps, ignore_steps=0):
    state = np.array(state0, dtype=float)
    states = []
    for step in range(ignore_steps + count_steps):
        state = map_func(*args, state)
        if np.isnan(state[0]):
            return np.array([])
        if step >= ignore_steps:
            states.append(state.copy())
    return np.array(states)

def Lyapunov_exponents(map_func, jac_func, args, state0, count_steps=50000, ignore_steps=10000):
    state = np.array(state0, dtype=float)
    for _ in range(ignore_steps):
        state = map_func(*args, state)
        if np.isnan(state[0]):
            return np.array([np.nan]*4)
    W = np.eye(4)
    log_sums = np.zeros(4)
    for _ in range(count_steps):
        J = jac_func(args[1], args[2], args[3], state[0])
        W = J @ W
        Q, R = np.linalg.qr(W)
        W = Q
        diag_R = np.maximum(np.abs(np.diag(R)), 1e-30)
        log_sums += np.log(diag_R)
        state = map_func(*args, state)
        if np.isnan(state[0]):
            break
    lyap_exps = np.sort(log_sums / count_steps)[::-1]
    return lyap_exps

def Projection_1d(coord):
    if len(coord) == 0: return
    x_values = coord[:, 0]
    plt.figure(figsize=(10, 3))
    plt.plot(x_values, lw=0.6, color='black')
    plt.xlabel('Номер итерации')
    plt.ylabel('x')
    plt.title("Траектория координаты x")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def Projection_2d(coord):
    if len(coord) == 0: return
    x, y, z, w = coord[:, 0], coord[:, 1], coord[:, 2], coord[:, 3]
    pairs = [(x, y, "x-y"), (x, z, "x-z"), (y, z, "y-z")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, (u, v, label) in zip(axes, pairs):
        axis.scatter(u, v, s=0.5, color='black', alpha=0.5)
        axis.set_xlabel(label[0])
        axis.set_ylabel(label[2])
        axis.set_title(f"Проекция {label}")
        axis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def Projection_3d(coord):
    if len(coord) == 0: return
    x, y, z = coord[:, 0], coord[:, 1], coord[:, 2]
    fig = plt.figure(figsize=(8, 6))
    axis = fig.add_subplot(111, projection='3d')
    axis.scatter(x, y, z, s=0.5, color='black', alpha=0.5)
    axis.set_xlabel('x')
    axis.set_ylabel('y')
    axis.set_zlabel('z')
    axis.set_title("3D проекция (x-y-z)")
    plt.tight_layout()
    plt.show()

def Sensitivity(map_func, args, state0, eps=1e-10, count_steps=200):
    state1 = np.array(state0, dtype=float)
    state2 = state1 + np.array([eps, 0.0, 0.0, 0.0])
    diffs = []
    for _ in range(count_steps):
        state1 = map_func(*args, state1)
        state2 = map_func(*args, state2)
        if np.isnan(state1[0]) or np.isnan(state2[0]):
            break
        diffs.append(np.linalg.norm(state1 - state2))
    if diffs:
        plt.figure(figsize=(8, 4))
        plt.semilogy(range(len(diffs)), diffs, lw=1.5, color='black')
        plt.xlabel("Итерация")
        plt.ylabel("log(||разность||)")
        plt.title("Чувствительность к начальным условиям")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

def Bifurcation_diagram(map_func, args_template, param_name, param_range,
                        ignored_steps=3000, steps_count=100):
    xp, ap = [], []
    state0 = np.array([0.1, 0.1, 0.1, 0.1])
    prev_state = state0.copy()
    idx = {'a':0, 'b':1, 'c':2, 'd':3}[param_name]
    for i, val in enumerate(param_range):
        current_args = list(args_template)
        current_args[idx] = val
        if i == 0:
            current_state = state0.copy()
        else:
            current_state = prev_state.copy()
        for _ in range(ignored_steps):
            current_state = map_func(*current_args, current_state)
            if np.isnan(current_state[0]):
                break
        else:
            for _ in range(steps_count):
                current_state = map_func(*current_args, current_state)
                if np.isnan(current_state[0]):
                    break
                xp.append(current_state[0])
                ap.append(val)
        prev_state = current_state
    if xp:
        plt.figure(figsize=(10, 6))
        plt.plot(ap, xp, ',', color='black', alpha=1, markersize=1)
        plt.xlabel(f'Параметр {param_name}')
        plt.ylabel('x_n')
        plt.title(f'Бифуркационная диаграмма')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    else:
        print(f"Диаграмма пуста")

if __name__ == "__main__":
    state0 = [0.1, 0.1, 0.1, 0.1]

    init_list = [
        [0.1, 0.1, 0.1, 0.1],
        [1.0, -0.5, 0.8, -0.3],
        [-1.0, 1.0, -0.5, 0.2],
        [0.0, 0.0, 0.0, 0.0]
    ]

    params_list = [
        (0.0, 0.801, 0.7, 0.01),
        (0.5, 1.344, 0.5, 0.964),
        (0.5, 1.29, 0.5, 0.915),
        (0.0, 0.3, 0.7, 0.01),
        (-0.1, 0.3, 0.9, 0.01),
        (-1.1255, -0.0246, 0.2196, -0.0803),
        (-1.3780, -0.2524, 0.0103, -0.0181),
        (-1.3004, -0.1246, 0.2696, -0.1503),
        (-1.2351, -0.2074, 0.1099, -0.1714),
        (-0.4137, 1.4803, 0.0443, 0.5916),
        (0.0697, 0.5406, 0.1753, 0.0032),
        (1.0882, 0.2600, -0.3013, 0.0241),
        (1.9487, -0.4603, -0.5091, -0.3799),
        (1.4957, 0.0433, 0.1783, 0.1425),
    ]

    for a, b, c, d in params_list:
        print(f"\nПараметры: a={a}, b={b}, c={c}, d={d}")
        args = (a, b, c, d)
        coord = Iterations(Henon_map, args, state0, 5000, 3000)
        if len(coord) > 0:
            Projection_1d(coord)
            Projection_2d(coord)
            Projection_3d(coord)
            Sensitivity(Henon_map, args, state0)
            lyap = Lyapunov_exponents(Henon_map, Jacobian, args, state0)
            print(f"Показатели Ляпунова: {lyap}")
            if np.isnan(lyap[0]):
                print("Уход на бесконечность")
            elif lyap[0] > 0 and lyap[1] > 0:
                print("Гиперхаос")
            elif lyap[0] > 0:
                print("Хаос")
            else:
                print("Регулярный режим")
            Bifurcation_diagram(Henon_map, args, 'a', np.linspace(a-0.2, a+0.2, 300))
            Bifurcation_diagram(Henon_map, args, 'b', np.linspace(b-0.15, b+0.15, 300))
        else:
            print("Траектория ушла на бесконечность")

    print("\nЗависимость аттрактора от начальных условий")
    check_init_params = [
        (-1.1255, -0.0246, 0.2196, -0.0803, "регулярный"),
        (-1.3780, -0.2524, 0.0103, -0.0181, "хаос"),
        (1.4957, 0.0433, 0.1783, 0.1425, "хаос"),
    ]

    for a, b, c, d, mode in check_init_params:
        print(f"\n{mode}: a={a}, b={b}, c={c}, d={d}")
        args = (a, b, c, d)
        for init in init_list:
            coord_init = Iterations(Henon_map, args, init, 2000, 1000)
            if len(coord_init) > 0:
                plt.figure(figsize=(6,5))
                plt.scatter(coord_init[:,0], coord_init[:,1], s=0.5, color='black', alpha=0.5)
                plt.xlabel('x')
                plt.ylabel('y')
                plt.title(f"Проекция x-y ({mode})")
                plt.grid(True, alpha=0.3)
                plt.show()

    print("\nВсе эксперименты завершены.")