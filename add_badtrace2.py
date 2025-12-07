import struct
import matplotlib.pyplot as plt
import numpy as np
import random
#18阶段样式的噪声

def read_sgy(sgynam='test.sgy'):
    """读取sgy格式地震数据文件"""
    try:
        binsgy = open(sgynam, 'rb')
    except IOError:
        print(f"无法打开文件: {sgynam}")
        return 0, 0, []

    fhead = binsgy.read(3600)
    nr = struct.unpack(">H", fhead[3212:3214])[0]  # 道数
    nsmp = struct.unpack(">H", fhead[3220:3222])[0]  # 采样点数

    data = []
    for ir in range(nr):
        trchead = binsgy.read(240)  # 跳过道头
        trcdata = binsgy.read(nsmp * 4)  # 读取道数据(4字节浮点数)

        # 解析浮点数据
        data1 = []
        for i in range(nsmp):
            data1.append(struct.unpack(">f", trcdata[i * 4:i * 4 + 4])[0])
        data.append(data1)

    binsgy.close()
    return nr, nsmp, data


def load_noise_samps(datapath=['./noise1/', './noise1/noise_list.txt'], evr=[0, -1, 1]):
    """加载噪声样本数据"""
    with open(datapath[1]) as f:
        lines = [i.split() for i in f.readlines()]
        nams = [i[0] for i in lines]
        nams = nams[evr[0]:evr[1]:evr[2]]

    nssamps = []
    for i, nam in enumerate(nams):
        sgynam = datapath[0] + nam
        nr, nsmp, data1 = read_sgy(sgynam)

        if nr == 0 or nsmp == 0:
            print(f"跳过无效文件: {sgynam}")
            continue

        # 重新组织数据为 (道数, 采样点数, 3分量) 格式
        try:
            data1 = [
                [[data1[ir][j], data1[ir + 1][j], data1[ir + 2][j]] for j in range(nsmp)] +
                [[0.0, 0.0, 0.0]] * (512 - nsmp)  # 补齐到512个采样点
                for ir in range(0, nr, 3)
            ]
            data1 = np.array(data1)
            nssamps.append({
                'xdata': data1,
                'tp': np.array([-9999.0] * data1.shape[0]),
                'ts': np.array([-9999.0] * data1.shape[0]),
                'dt': 0.001
            })

        except Exception as e:
            print(f"处理噪声样本 {nam} 出错: {e}")

    return nssamps


# 改进的可视化函数，更清晰地展示不良道
def pltdata(bo, biaoqiann, sample_idx=0):
    """可视化指定样本的数据和标签，突出显示不良道"""
    plt.figure(figsize=(12, 8))

    # 获取指定样本
    sample_bo = bo[sample_idx]
    sample_biaoqian = biaoqiann[sample_idx]

    for i in range(12):  # 遍历12道
        # 绘制原始数据（叠加偏移，避免道重叠）
        offset = i + 1  # 道间偏移量
        plt.plot(sample_bo[i, :, 0] + offset, 'k-', alpha=0.7, linewidth=1, label='X' if i == 0 else "")
        plt.plot(sample_bo[i, :, 1] + offset, 'b-', alpha=0.7, linewidth=1, label='Y' if i == 0 else "")
        plt.plot(sample_bo[i, :, 2] + offset, 'r-', alpha=0.7, linewidth=1, label='Z' if i == 0 else "")

        # 绘制标签（仅标记有效部分，避免干扰）
        plt.plot(sample_biaoqian[i, :, 0] + offset, 'g--', linewidth=1.5, label='P' if i == 0 else "")
        # plt.plot(sample_biaoqian[i, :, 1] + offset, 'y--', linewidth=1.5, label='S' if i == 0 else "")

        # # 不良道标记：仅对噪声道的标签置零区域标红
        # if np.any(sample_biaoqian[i] == 0):
        #     plt.axhspan(offset - 0.5, offset + 0.5, facecolor='red', alpha=0.2, label='不良道' if i == 0 else "")

    # 标题：动态显示样本编号
    plt.title(f'样本 {sample_idx + 1} 数据可视化（含不良道）', fontsize=14, fontweight='bold')
    plt.xlabel('采样点', fontsize=12)
    plt.ylabel('道偏移（避免重叠）', fontsize=12)
    plt.legend(loc='upper right', fontsize=10)
    plt.tight_layout()  # 自动调整布局
    plt.show()


if __name__ == '__main__':
    # 设置随机种子，保证结果可复现
    random.seed(42)
    np.random.seed(42)
    noise_level_range = [0.5, 2.0]  # 调整噪声缩放范围（更贴合原始数据）

    # 读取主数据
    bo = np.load('data_10_28/test/double_bo_output_down_decaynoise15_12w.npy')[60000:]   # 取前2个样本测试
    biaoqiann = np.load('data_10_28/test/double_biaoqian_filtered_output_down_decaynoise15_12w.npy')[60000:]
    full_bianqian = np.load('data_10_28/test/double_biaoqian_full_output_down_decaynoise15_12w.npy')[60000:]
    print(f"原始数据形状: bo={bo.shape}, biaoqiann={biaoqiann.shape}")

    # 加载噪声数据
    print("加载噪声数据...")
    noise_samples = load_noise_samps(datapath=['../noise1/', '../noise1/noise_list.txt'])

    # 确定需要添加不良道的样本数量（测试用100%样本）
    total_samples = bo.shape[0]
    num_samples_to_modify = int(total_samples * 0.15)
    modify_indices = random.sample(range(total_samples), num_samples_to_modify)
    ran1 = 0.1
    ran2 = 0.1
    # 创建副本以避免修改原始数据
    modified_bo = bo.copy()
    modified_biaoqiann = biaoqiann.copy()
    full_modified_biaoqiann = biaoqiann.copy()
    # 为选中的样本添加不良道（叠加噪声，保留原始数据形态）
    for idx in modify_indices:
        # print(f"处理样本 {idx}...")
        sample = modified_bo[idx]  # 当前样本的12道数据

        # 随机选择1-3个道作为不良道
        num_bad_traces = random.randint(1, 2)
        bad_trace_indices = random.sample(range(12), num_bad_traces)
        # print(f"  选择道 {bad_trace_indices} 作为不良道")

        for trace_idx in bad_trace_indices:



            # 1. 随机选择一个噪声样本
            noise_sample_idx = random.randint(0, len(noise_samples) - 1)
            noise_samp = noise_samples[noise_sample_idx]

            # 2. 随机选择噪声样本中的一道（根据实际道数）
            num_noise_traces = noise_samp['xdata'].shape[0]
            noise_trace_idx = random.randint(0, num_noise_traces - 1)
            noise_data = noise_samp['xdata'][noise_trace_idx]

            # 检查噪声道形状是否匹配
            if noise_data.shape != (512, 3):
                print(f"  警告：噪声道形状不匹配 {noise_data.shape}，跳过该噪声道")
                continue

            # 3. 计算缩放因子（基于标准差，让噪声更自然）
            data_std = np.std(sample[trace_idx])  # 原始道的标准差
            noise_std = np.std(noise_data)        # 噪声道的标准差
            if noise_std == 0:
                print("  警告：噪声数据无波动，跳过")
                continue
            ampr = data_std / (random.uniform(*noise_level_range) * noise_std)
            ampr = random.uniform(0.1,0.7) * ampr

            # 生成横坐标数据，这里模拟0到500的范围，步长1
            for z in range(3):
                x = np.arange(0, 512, 1)
                ran1 = random.uniform(0.2, 0.6)
                ran2 = random.uniform(0.2, 0.5)

                # 生成基础的平滑曲线数据，这里简单用正弦和余弦组合模拟类似图中中间那几条平滑曲线的趋势
                # 可以根据实际需求调整公式来更贴近原图趋势 0.5上下幅度 0.02 循环周期
                base_signal = ran1 * np.sin(0.04 * x) + ran2 * np.cos(0.05 * x)
                sample[trace_idx, :, z] = base_signal + ampr * noise_data[:,z]
            base_signal = ran1 * np.sin(0.04 * x) + ran2 * np.cos(0.05 * x)
            sample[trace_idx, :, 1] = -base_signal + ampr * noise_data[:,1]



            # 5. 标记标签：仅对噪声道的标签置零（模拟失效）
            modified_biaoqiann[idx, trace_idx, :] = 0  # 整道标签置零
            full_modified_biaoqiann[idx, trace_idx, :] = 0 
    '''
    # 可视化原始数据和处理后的数据
    print("可视化原始数据...")
    for i in range(2):
        pltdata(bo, biaoqiann, sample_idx=i)

    print("可视化添加不良道后的数据...")
    for i in range(2):
        pltdata(modified_bo, modified_biaoqiann, sample_idx=i)
    '''
    # 保存处理后的数据
    np.save('data_10_28/test/double_bo_60000_badtrace15_2.npy', modified_bo)
    np.save('data_10_28/test/double_biaoqian_filtered_60000_badtrace15_2.npy', modified_biaoqiann)
    np.save('data_10_28/test/double_biaoqian_full_60000_badtrace15_2.npy', full_modified_biaoqiann)
    print(f"处理完成！共为{num_samples_to_modify}个样本添加了不良道")