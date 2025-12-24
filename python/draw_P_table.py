import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from pathlib import Path

def read_area_file(filename):
    with open(filename, 'r') as file:
        x_min, x_max = map(float, file.readline().split())
        y_min, y_max = map(float, file.readline().split())
        z_min, z_max = map(float, file.readline().split())
        
        nx, ny, nz = map(int, file.readline().split())
    return x_min, x_max, z_min, z_max, nx, nz

def read_output_file(filename, nx, nz):
    data = np.loadtxt(filename)
    return np.flipud(data.reshape((nz, nx)))  # flipud - переворачиваем по вертикали

def create_grid(x_min, x_max, z_min, z_max, nx, nz):
    x_edges = np.linspace(x_min, x_max, nx + 1)
    z_edges = np.linspace(z_min, z_max, nz + 1)
    return x_edges, z_edges

def plot_cells(title_name, x_edges, z_edges, data, cmap='viridis'):
    fig, ax = plt.subplots(figsize=(10, 10))

    # Настройка осей
    ax.set_xlim(0, 4500)
    ax.set_ylim(-1500, 0)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.xaxis.set_ticks_position('top')  # Ось сверху
    ax.xaxis.set_label_position('top')  # Метка сверху    
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Z', fontsize=12)
    #ax.set_title('Значения в ячейках', fontsize=14)
    
    # Нормализация данных
    norm = plt.Normalize(vmin=np.min(data), vmax=np.max(data))
    # Градиент зеленого
    cmap = LinearSegmentedColormap.from_list('mono_green', ['#e8f5e9', '#2e7d32'])
    
    # Рисование ячеек с текстом
    for i in range(len(z_edges) - 1):
        for j in range(len(x_edges) - 1):
            # Координаты центра ячейки
            x_center = (x_edges[j] + x_edges[j+1]) / 2
            z_center = (z_edges[i] + z_edges[i+1]) / 2
            value = data[i, j]
            
            # Создание прямоугольника
            rect = Rectangle(
                (x_edges[j], z_edges[i]),
                x_edges[j+1] - x_edges[j],
                z_edges[i+1] - z_edges[i],
                facecolor=cmap(norm(value)),
                edgecolor='black',
                linewidth=0.5
            )
            ax.add_patch(rect)
            
            # Добавление текста (значения) в центр ячейки
            ax.text(
                x_center, z_center, 
                f"{value:.2f}",  # Форматирование до 2 знаков после запятой
                ha='center', va='center',
                fontsize=10,
                color='black' if norm(value) < 0.5 else 'white'  # Автовыбор цвета текста
            )
    
    # Цветовая шкала
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Значения', shrink=0.8)
    plt.title(title_name)
    plt.tight_layout()
    plt.show()

def main():
    project_root = Path(__file__).parent.parent

    # for i in range(1, 946):
    for i in range(2, 3):
        filename1 = project_root / "dataset_dima" / "areas" / f"area_0725.txt"
        filename2 = project_root / "dataset_dima" / "output" / f"output_0718.txt"
        filename3 = project_root / "dataset_dima" / f"output_0001.txt"

        # Чтение параметров области
        x_min, x_max, z_min, z_max, nx, nz = read_area_file(filename1)
        
        # Чтение данных
        data = read_output_file(filename3, nx, nz)
        
        # Создание сетки
        x_edges, z_edges = create_grid(x_min, x_max, z_min, z_max, nx, nz)
        
        # Построение графика
        plot_cells('', x_edges, z_edges, data, cmap='plasma')

if __name__ == "__main__":
    main()