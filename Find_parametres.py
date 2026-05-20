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
    return np.array([[-2*x, -b, c, -d], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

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

def Lyapunov_exponents(map_func, jac_func, args, state0, count_steps=30000, ignore_steps=5000):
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
            return np.array([np.nan]*4)
    lyap = np.sort(log_sums / count_steps)[::-1]
    return lyap

def Define_mode(lyap):
    if np.isnan(lyap[0]):
        return "Уход на бесконечность"
    if lyap[0] > 0 and lyap[1] > 0:
        return "Гиперхаос"
    elif lyap[0] > 0:
        return "Хаос"
    else:
        return "Регулярный режим"

def Search_near_parameters(a0, b0, c0, d0, mode_name, state0, radius_a=0.15, radius_b=0.15, radius_c=0.15, radius_d=0.15, grid_size=6):
    print(f"Поиск режима: {mode_name}")
    print(f"Стартовые параметры:")
    print(f"a={a0}, b={b0}, c={c0}, d={d0}")
    a_values = np.linspace(a0-radius_a, a0+radius_a, grid_size)
    b_values = np.linspace(b0-radius_b, b0+radius_b, grid_size)
    c_values = np.linspace(c0-radius_c, c0+radius_c, grid_size)
    d_values = np.linspace(d0-radius_d, d0+radius_d, grid_size)
    found = []
    total = len(a_values)*len(b_values)*len(c_values)*len(d_values)
    counter = 0
    for a in a_values:
        for b in b_values:
            for c in c_values:
                for d in d_values:
                    counter += 1
                    args = (a, b, c, d)
                    lyap = Lyapunov_exponents(Henon_map, Jacobian, args, state0, count_steps=15000, ignore_steps=3000)
                    mode = Define_mode(lyap)
                    if mode == mode_name:
                        found.append((a, b, c, d, lyap))
                        print(f"\nНайден {mode_name}:")
                        print(f"a={a:.4f}, b={b:.4f}, c={c:.4f}, d={d:.4f}")
                        print(f"Показатели Ляпунова: {lyap}")
                    if counter % 50 == 0:
                        print(f"Проверено: {counter} / {total}")
    return found

def Show_attractor(a, b, c, d, state0):
    args = (a, b, c, d)
    coord = Iterations(Henon_map, args, state0, count_steps=5000, ignore_steps=3000)
    if len(coord) == 0:
        print("Траектория ушла на бесконечность")
        return
    plt.figure(figsize=(6,5))
    plt.scatter(coord[:,0], coord[:,1], s=0.5, color='black', alpha=0.5)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(f"a={a:.3f}, b={b:.3f}, c={c:.3f}, d={d:.3f}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    state0 = [0.1, 0.1, 0.1, 0.1]
    params_list = [
    (0.0, 0.8, 0.7, 0.0, "Хаос"),
    (0.5, 1.3, 0.5, 1.0, "Гиперхаос"),
    (0.5, 1.3, 0.5, 0.9, "Хаос"),
    (0.0, 0.3, 0.7, 0.0, "Регулярный режим"),
    (-0.1, 0.3, 0.9, 0.0, "Хаос"),
    (-1.1, 0.0, 0.2, -0.1, "Регулярный режим"),
    (-1.4, -0.3, 0.0, 0.0, "Хаос"),
    (-1.3, -0.1, 0.3, -0.2, "Хаос"),
    (-1.2, -0.2, 0.1, -0.2, "Регулярный режим"),
    (-0.4, 1.5, 0.0, 0.6, "Хаос"),
    (0.1, 0.5, 0.2, 0.0, "Регулярный режим"),
]
    all_found = []
    for a0, b0, c0, d0, mode_name in params_list:
        found = Search_near_parameters(a0, b0, c0, d0, mode_name, state0, radius_a=0.08, radius_b=0.08, radius_c=0.08, radius_d=0.08, grid_size=5)
    print("ИТОГОВЫЕ НАЙДЕННЫЕ ПАРАМЕТРЫ")
    for i, (a, b, c, d, lyap) in enumerate(all_found, 1):
        mode = Define_mode(lyap)
        print(f"{i}) {mode}")
        print(f"a={a:.4f}, b={b:.4f}, c={c:.4f}, d={d:.4f}")
        print(f"Показатели Ляпунова: {lyap}\n")
    print("\nПостроение найденных аттракторов\n")
    for i, (a, b, c, d, lyap) in enumerate(all_found[:10]):
        Show_attractor(a, b, c, d, state0)
    print("\nПоиск завершён.")