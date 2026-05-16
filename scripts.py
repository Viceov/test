import numpy as np


def gauss_solve(A, b):
    """
    Решение системы линейных уравнений Ax = b методом Гаусса.

    Параметры:
    A - квадратная матрица коэффициентов (list of lists or numpy array)
    b - вектор правой части (list or numpy array)

    Возвращает:
    x - вектор решения
    """
    # Преобразуем в float для корректных делений и копируем, чтобы не менять исходные
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).reshape(-1, 1)

    n = len(A)

    # Создаем расширенную матрицу
    aug = np.hstack([A, b])

    # Прямой ход (приведение к верхнетреугольному виду)
    for i in range(n):
        # Поиск главного элемента (для улучшения численной устойчивости)
        max_row = np.argmax(np.abs(aug[i:, i])) + i
        if np.abs(aug[max_row, i]) < 1e-15:
            raise ValueError("Матрица вырождена или система не имеет единственного решения")

        # Меняем строки местами, если нужно
        if max_row != i:
            aug[[i, max_row]] = aug[[max_row, i]]

        # Нормируем текущую строку (делаем 1 на диагонали) - необязательный, но удобный шаг
        aug[i] = aug[i] / aug[i, i]

        # Обнуляем элементы ниже диагонали
        for j in range(i + 1, n):
            factor = aug[j, i]
            aug[j] = aug[j] - factor * aug[i]

    # Обратный ход
    x = np.zeros((n, 1))
    for i in range(n - 1, -1, -1):
        x[i] = aug[i, -1] - np.sum(aug[i, i + 1:n] * x[i + 1:n].flatten())

    return x.flatten()


def gauss_solve_pure(a, b):
    """
    Альтернативная версия без NumPy (только стандартные списки).

    a - матрица коэффициентов (list of lists)
    b - вектор правой части (list)
    """
    n = len(a)
    # Создаем копии
    a = [row[:] for row in a]
    b = b[:]

    # Прямой ход
    for i in range(n):
        # Поиск главного элемента
        max_row = i
        max_val = abs(a[i][i])
        for k in range(i + 1, n):
            if abs(a[k][i]) > max_val:
                max_val = abs(a[k][i])
                max_row = k

        if max_val < 1e-15:
            raise ValueError("Матрица вырождена")

        # Перестановка строк
        if max_row != i:
            a[i], a[max_row] = a[max_row], a[i]
            b[i], b[max_row] = b[max_row], b[i]

        # Нормализация строки
        pivot = a[i][i]
        for j in range(i, n):
            a[i][j] /= pivot
        b[i] /= pivot

        # Исключение нижестоящих переменных
        for k in range(i + 1, n):
            factor = a[k][i]
            for j in range(i, n):
                a[k][j] -= factor * a[i][j]
            b[k] -= factor * b[i]

    # Обратный ход
    x = [0] * n
    for i in range(n - 1, -1, -1):
        x[i] = b[i] - sum(a[i][j] * x[j] for j in range(i + 1, n))

    return x


# Примеры использования
if __name__ == "__main__":
    # Пример 1: небольшая система
    # 2x + 3y = 8
    # 3x + 4y = 11
    A1 = [[2, 3], [3, 4]]
    b1 = [8, 11]

    print("Система 1:")
    print("2x + 3y = 8")
    print("3x + 4y = 11")

    # Решение с NumPy версией
    sol1 = gauss_solve(A1, b1)
    print(f"Решение (NumPy): x = {sol1[0]:.2f}, y = {sol1[1]:.2f}")

    # Решение с pure Python версией
    sol1_pure = gauss_solve_pure(A1, b1)
    print(f"Решение (pure): x = {sol1_pure[0]:.2f}, y = {sol1_pure[1]:.2f}")
    print()

    # Пример 2: система 3x3
    # x + y + z = 6
    # 2x + 3y + z = 14
    # x + 2y + 3z = 14
    A2 = [[1, 1, 1], [2, 3, 1], [1, 2, 3]]
    b2 = [6, 14, 14]

    print("Система 2:")
    print("x + y + z = 6")
    print("2x + 3y + z = 14")
    print("x + 2y + 3z = 14")

    sol2 = gauss_solve(A2, b2)
    print(f"Решение: x = {sol2[0]:.2f}, y = {sol2[1]:.2f}, z = {sol2[2]:.2f}")
    print()

    # Пример 3: сравнение с встроенным решателем NumPy
    try:
        import numpy as np

        # Решение через linalg.solve
        sol_np = np.linalg.solve(A2, b2)
        print("Проверка через np.linalg.solve:", sol_np)

        # Проверка правильности решения
        print("\nПроверка подстановкой:")
        for i in range(len(A2)):
            result = sum(A2[i][j] * sol2[j] for j in range(len(sol2)))
            print(f"Уравнение {i + 1}: {result:.2f} = {b2[i]}")
    except ImportError:
        print("NumPy не установлен для сравнения")