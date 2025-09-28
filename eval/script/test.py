import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib.font_manager as fm

# 设置中文字体支持
def setup_chinese_font():
    """
    设置中文字体支持，解决中文显示问题
    """
    try:
        # 方法1: 使用系统支持的中文字体
        font_list = [
            'SimHei',           # 黑体
            'Microsoft YaHei',  # 微软雅黑
            'SimSun',           # 宋体
            'KaiTi',            # 楷体
            'FangSong',         # 仿宋
            'Arial Unicode MS', # Mac系统
            'WenQuanYi Micro Hei', # Linux系统
            'DejaVu Sans'       # 备选字体
        ]
        
        # 查找可用的中文字体
        available_fonts = set(f.name for f in fm.fontManager.ttflist)
        for font_name in font_list:
            if font_name in available_fonts:
                # 设置字体
                plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
                print(f"使用字体: {font_name}")
                return True
        
        # 如果以上字体都不可用，尝试其他方法
        print("警告: 未找到常见中文字体，尝试使用默认字体")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        return False
        
    except Exception as e:
        print(f"字体设置错误: {e}")
        return False

# 读取txt文件
def read_data_from_file(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # 处理数据 - 分割字符串并转换为浮点数
    data_str = content.replace('/n', ' ').split()
    data = [float(x) for x in data_str if float(x) > 0.01]
    return data

# 绘制log2直方图并保存
def plot_and_save_log2_histogram(data, bin_width=0.005, save_path=None, dpi=300):
    # 设置中文字体（必须在这里调用）
    setup_chinese_font()
    
    # 计算合适的bins数量
    data_min = min(data)
    data_max = max(data)
    num_bins = int((data_max - data_min) / bin_width) + 1
    
    # 创建直方图
    plt.figure(figsize=(12, 7))
    n, bins, patches = plt.hist(data, bins=num_bins, edgecolor='black', alpha=0.7, log=True)
    
    # 设置y轴为log2尺度
    plt.yscale('log', base=4)
    
    # 设置图表标题和标签
    plt.title('数据分布直方图 (log2尺度, 区间宽度: {})'.format(bin_width), fontsize=14)
    plt.xlabel('数值', fontsize=12)
    plt.ylabel('频数 (log4)', fontsize=12)
    
    # 添加网格
    plt.grid(axis='y', alpha=0.3)
    plt.grid(axis='x', alpha=0.3)
    
    # 显示统计信息
    print(f"数据总数: {len(data)}")
    print(f"最小值: {min(data):.6f}")
    print(f"最大值: {max(data):.6f}")
    print(f"平均值: {np.mean(data):.6f}")
    print(f"标准差: {np.std(data):.6f}")
    print(f"中位数: {np.median(data):.6f}")
    
    # 添加数据统计信息到图表
    stats_text = f'n = {len(data)}\nmin = {min(data):.4f}\nmax = {max(data):.4f}\nmean = {np.mean(data):.4f}'
    # plt.annotate(stats_text, xy=(0.02, 0.98), xycoords='axes fraction', 
    #             verticalalignment='top', fontsize=10,
    #             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"图片已保存至: {save_path}")
    
    plt.show()
    
    return n, bins

# 如果中文仍然无法显示，使用这个英文版本
def plot_and_save_log2_histogram_english(data, bin_width=0.005, save_path=None, dpi=300):
    """
    英文版本，确保在任何系统都能正常显示
    """
    # 计算合适的bins数量
    data_min = min(data)
    data_max = max(data)
    num_bins = int((data_max - data_min) / bin_width) + 1
    
    # 创建直方图
    plt.figure(figsize=(12, 7))
    n, bins, patches = plt.hist(data, bins=num_bins, edgecolor='black', alpha=0.7, log=True)
    
    # 设置y轴为log2尺度
    plt.yscale('log', base=10)
    
    # 设置图表标题和标签（英文）
    plt.title('Data Distribution Histogram (log2 scale, bin width: {})'.format(bin_width), fontsize=14)
    plt.xlabel('Value', fontsize=12)
    plt.ylabel('Frequency (log10)', fontsize=12)
    
    # 添加网格
    plt.grid(axis='y', alpha=0.3)
    plt.grid(axis='x', alpha=0.3)
    
    # 显示统计信息
    print(f"数据总数: {len(data)}")
    print(f"最小值: {min(data):.6f}")
    print(f"最大值: {max(data):.6f}")
    print(f"平均值: {np.mean(data):.6f}")
    
    # 添加数据统计信息到图表（英文）
    stats_text = f'n = {len(data)}\nmin = {min(data):.4f}\nmax = {max(data):.4f}\nmean = {np.mean(data):.4f}'
    # plt.annotate(stats_text, xy=(0.02, 0.98), xycoords='axes fraction', 
    #             verticalalignment='top', fontsize=10,
    #             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"图片已保存至: {save_path}")
    
    plt.show()
    
    return n, bins

# 主程序
if __name__ == "__main__":
    # 请将 'your_file.txt' 替换为你的实际文件名
    filename = '/env/Projects/tqd/GEM/eval/script/iou.txt'
    # 设置保存路径（可以修改为任意路径和文件名）
    save_path = '/env/Projects/tqd/GEM/eval/script/histogram_log10.png'  # 默认保存在当前目录
    
    try:
        # 读取数据
        data = read_data_from_file(filename)
        print(f"成功读取 {len(data)} 个数据点")
        
        # 首先尝试中文版本
        try:
            n, bins = plot_and_save_log2_histogram_english(data, bin_width=0.0005, save_path=save_path.replace('.png', '_en.png'))
        except:
            print("中文显示失败，尝试英文版本...")
            # 如果中文失败，使用英文版本
            n, bins = plot_and_save_log2_histogram_english(data, bin_width=0.0005, save_path=save_path.replace('.png', '_en.png'))
        
    except FileNotFoundError as e:
        print(e)
        print(f"错误: 找不到文件 '{filename}'")
    except Exception as e:
        print(f"处理文件时出错: {e}")

# 显示系统中所有可用字体
def show_available_fonts():
    """
    显示系统中所有可用的字体
    """
    fonts = [f.name for f in fm.fontManager.ttflist]
    print("可用字体列表:")
    for i, font in enumerate(sorted(set(fonts))):
        print(f"{i+1:3d}. {font}")
    print(f"\n总共 {len(set(fonts))} 种字体")

# 查找包含中文的字体
def find_chinese_fonts():
    """
    查找支持中文的字体
    """
    chinese_keywords = ['hei', 'song', 'kai', 'fang', 'yahei', 'sim', 'micro', 'wenquan', 'unicode']
    fonts = set(f.name for f in fm.fontManager.ttflist)
    
    chinese_fonts = []
    for font in fonts:
        if any(keyword in font.lower() for keyword in chinese_keywords):
            chinese_fonts.append(font)
    
    print("可能支持中文的字体:")
    for i, font in enumerate(sorted(chinese_fonts)):
        print(f"{i+1:2d}. {font}")
    
    return chinese_fonts

# 测试字体显示
def test_font_display():
    """
    测试字体显示
    """
    setup_chinese_font()
    
    plt.figure(figsize=(10, 6))
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    
    plt.plot(x, y)
    plt.title('中文标题测试 - Chinese Title Test')
    plt.xlabel('X轴 - X Axis')
    plt.ylabel('Y轴 - Y Axis')
    plt.grid(True)
    plt.show()

# # 如果需要手动安装字体，可以使用以下代码检测
# if __name__ == "__main__":
#     # 显示字体信息
#     print("=== 字体信息 ===")
#     show_available_fonts()
#     print("\n=== 中文字体 ===")
#     find_chinese_fonts()
    
#     # 测试字体显示
#     print("\n=== 测试字体显示 ===")
#     test_font_display()