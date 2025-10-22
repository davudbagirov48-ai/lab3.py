# 📘 Лабораторна робота №3
# Тема: Чисельні методи розв’язання нелінійних рівнянь
# Виконав: Багіров Давуд, ФІТ-2-8, Варіант №2
# Рівняння: f(x) = 3x^4 + 4x^3 - 12x^2 - 5

import numpy as np
import matplotlib.pyplot as plt

try:
    import numdifftools as nd
except ImportError:
    import os
    os.system('pip install numdifftools')
    import numdifftools as nd


# === 1. Задання функції ===
def f(x):
    return 3*x**4 + 4*x**3 - 12*x**2 - 5


# === 2. Відокремлення коренів ===
def find_segments(f, a=-10, b=10, step=0.5):
    x_vals = np.arange(a, b + step, step)
    segments = []
    prev_x, prev_y = x_vals[0], f(x_vals[0])
    for x in x_vals[1:]:
        y = f(x)
        if prev_y * y < 0:
            segments.append((prev_x, x))
        prev_x, prev_y = x, y
    return segments


# === 3. Метод Ньютона ===
def newton_method(f, a, b, eps=0.0001):
    f1 = nd.Derivative(f, n=1)
    f2 = nd.Derivative(f, n=2)
    if f(a) * f2(a) > 0:
        x = a
    else:
        x = b
    iteration = 0
    while True:
        iteration += 1
        x_next = x - f(x) / f1(x)
        if abs(x_next - x) < eps:
            break
        x = x_next
    return x_next, iteration


# === 4. Комбінований метод ===
def combined_method(f, a, b, eps=0.0001):
    f1 = nd.Derivative(f, n=1)
    f2 = nd.Derivative(f, n=2)
    if f(a) * f2(a) > 0:
        a0, b0 = a, b
    else:
        a0, b0 = b, a
    iteration = 0
    while abs(b0 - a0) > eps:
        iteration += 1
        a1 = a0 - f(a0) * (b0 - a0) / (f(b0) - f(a0))
        b1 = b0 - f(b0) / f1(b0)
        a0, b0 = a1, b1
    x = (a0 + b0) / 2
    return x, iteration


# === 5. Головна частина програми ===
def main():
    print("📘 Лабораторна робота №3 — Багіров Давуд, ФІТ-2-8, Варіант 2")
    print("Тема: Метод Ньютона та комбінований метод\n")

    # Знаходимо відрізки, де є корені
    segments = find_segments(f)
    print("🔹 Відокремлені відрізки, де є корені:")
    for seg in segments:
        print(f"  [{seg[0]}, {seg[1]}]")

    # Будуємо графік функції
    x = np.linspace(-5, 5, 400)
    y = f(x)
    plt.figure(figsize=(8, 5))
    plt.plot(x, y, label='f(x)')
    plt.axhline(0, color='black', linewidth=1)
    for a, b in segments:
        plt.axvspan(a, b, color='orange', alpha=0.3)
    plt.title("Графік функції f(x) = 3x⁴ + 4x³ - 12x² - 5")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Обчислення коренів
    eps = 0.0001
    for a, b in segments:
        print(f"\n📍 Відрізок [{a}, {b}]")
        xn, itn = newton_method(f, a, b, eps)
        print(f"Метод Ньютона → x = {xn:.6f}, ітерацій: {itn}")
        xc, itc = combined_method(f, a, b, eps)
        print(f"Комбінований метод → x = {xc:.6f}, ітерацій: {itc}")

    print("\n✅ Висновок:")
    print("Метод Ньютона збігається швидше, але вимагає правильного початкового наближення.")
    print("Комбінований метод стабільніший і забезпечує збіжність навіть при менш вдалому старті.")


# === 6. Запуск програми ===
if __name__ == "__main__":
    main()
