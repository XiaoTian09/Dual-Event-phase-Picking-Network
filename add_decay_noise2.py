# -*- coding: utf-8 -*-
# @Author  : Pan JiaLi
# @FileName: add_decay_noise.py
# @action  :    添加噪声了的数据额外加上，而不是覆盖原数据
# @Time    : 2025/9/11 16:16

# -*- coding: utf-8 -*-
"""
地震数据噪声增强处理脚本
修改：30%的数据添加噪声，其中15%为衰减噪声（数据集A），15%为非衰减噪声（数据集B）
      噪声信噪比分为[5,10]、[10,15]、[15,20]三个区间，各占10%总数据量
"""
import random
import math
import numpy as np
import copy as cp
import struct

random.seed(9)


def random_list(start, stop, length):
    if length >= 0:
        length = int(length)
    start, stop = (int(start), int(stop)) if start <= stop else (int(stop), int(start))
    random_list = []
    for i in range(length):
        random_list.append(random.randint(start, stop))
    return random_list


def random_uniform(rg=[[0.02, 0.1], [0.1, 0.6]]):
    idx = random.randint(0, len(rg) - 1)
    return random.uniform(rg[idx][0], rg[idx][1])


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
        data1 = [
            [[data1[ir][j], data1[ir + 1][j], data1[ir + 2][j]] for j in range(nsmp)] +
            [[0.0, 0.0, 0.0]] * (512 - nsmp)  # 补齐到512个采样点
            for ir in range(0, nr, 3)
        ]
        data1 = np.array(data1)

        # 确保数据形状正确
        if data1.shape != (nr // 3, 512, 3):
            print(f"警告: 文件 {sgynam} 的数据形状异常: {data1.shape}")

        nssamps.append({
            'xdata': data1,
            'tp': np.array([-9999.0] * data1.shape[0]),
            'ts': np.array([-9999.0] * data1.shape[0]),
            'dt': 0.001
        })

    return nssamps


def add_noise_to_sample(sample, noise_sample, snr_db, apply_decay=False):
    """
    对单个样本添加指定信噪比的噪声
    apply_decay: 是否应用道间衰减 (True: 衰减噪声, False: 非衰减噪声)
    """
    noise_data = noise_sample.copy()

    # 确保噪声数据和样本数据维度匹配
    min_traces = min(sample.shape[0], noise_data.shape[0])
    min_samples = min(sample.shape[1], noise_data.shape[1])

    # 截取匹配的部分
    data_slice = sample[:min_traces, :min_samples, :]
    noise_slice = noise_data[:min_traces, :min_samples, :].copy()  # 使用copy避免修改原始噪声数据

    # 如果需要应用衰减，从第一道到最后一道线性衰减
    if apply_decay and min_traces > 1:
        # 生成衰减系数，从1线性衰减到0.1
        decay_factors = np.linspace(1.0, 0.3, min_traces)
        # 应用衰减到每一道
        for i in range(min_traces):
            noise_slice[i] *= decay_factors[i]

    # 计算信号功率和噪声功率
    signal_power = np.mean(data_slice ** 2)
    noise_power = np.mean(noise_slice ** 2)

    # 避免除以零
    if noise_power == 0:
        print("警告：噪声功率为零，返回原始样本")
        return sample

    # 根据信噪比计算噪声缩放因子
    scale_factor = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))

    # 复制原始样本并添加噪声（仅在匹配维度部分添加）
    sample_with_noise = sample.copy()
    sample_with_noise[:min_traces, :min_samples, :] += scale_factor * noise_slice

    return sample_with_noise


def process_data_with_noise(original_data, noise_samples,per=30):
    """
    核心逻辑：30%的数据添加噪声，其中15%为衰减噪声（数据集A），15%为非衰减噪声（数据集B）
    噪声信噪比分为[5,10]、[10,15]、[15,20]三个区间，各占10%总数据量
    """
    num_samples = original_data.shape[0]

    # 计算各部分样本数量
    total_noise_percent = per  # 总噪声比例
    dataset_a_percent = 50  # 衰减噪声比例
    dataset_b_percent = 50  # 非衰减噪声比例
    

    num_total_noise = int(num_samples * total_noise_percent / 100)
    num_dataset_a = int(num_total_noise * dataset_a_percent / 100)
    num_dataset_b = int(num_total_noise * dataset_b_percent / 100)
    num_per_snr_group = int(num_dataset_a / 3)
    print('num_total_noise:', num_total_noise)
    print('num_dataset_a:', num_dataset_a)
    print('num_dataset_b:', num_dataset_b)
    print('num_per_snr_group:',num_per_snr_group)
    # 确保数量正确（处理四舍五入误差）
    if num_dataset_a + num_dataset_b != num_total_noise:
        num_dataset_a = num_total_noise - num_dataset_b

    # 随机挑选要添加噪声的样本索引（无重复）
    all_noise_indices = np.random.choice(num_samples, num_total_noise, replace=False)
    dataset_a_indices = all_noise_indices[:num_dataset_a]  # 前15%作为衰减噪声数据集
    dataset_b_indices = all_noise_indices[num_dataset_a:]  # 后15%作为非衰减噪声数据集

    # 为每个数据集按SNR区间分配索引
    a_snr1_indices = dataset_a_indices[:num_per_snr_group]  # A集[5,10]
    a_snr2_indices = dataset_a_indices[num_per_snr_group:2 * num_per_snr_group]  # A集[10,15]
    a_snr3_indices = dataset_a_indices[2 * num_per_snr_group:]  # A集[15,20]

    b_snr1_indices = dataset_b_indices[:num_per_snr_group]  # B集[5,10]
    b_snr2_indices = dataset_b_indices[num_per_snr_group:2 * num_per_snr_group]  # B集[10,15]
    b_snr3_indices = dataset_b_indices[2 * num_per_snr_group:]  # B集[15,20]

    # 初始化结果数组和记录
    processed_data = original_data.copy()
    snr_records = np.full(num_samples, -1.0, dtype=np.float32)  # -1表示原始样本
    noise_type_records = np.full(num_samples, 'original', dtype='U10')  # 记录噪声类型

    # 定义SNR区间
    snr_ranges = [
        [5, 10],  # 低信噪比
        [10, 15],  # 中信噪比
        [15, 20]  # 高信噪比
    ]

    # 处理数据集A（衰减噪声）的三个SNR区间
    for i, indices in enumerate([a_snr1_indices, a_snr2_indices, a_snr3_indices]):
        for idx in indices:
            noise_idx = random.randint(0, len(noise_samples) - 1)
            selected_noise = noise_samples[noise_idx]['xdata']
            random_snr = random.uniform(snr_ranges[i][0], snr_ranges[i][1])
            processed_data[idx] = add_noise_to_sample(original_data[idx], selected_noise, random_snr, apply_decay=True)
            snr_records[idx] = random_snr
            noise_type_records[idx] = 'decay'  # 衰减噪声

    # 处理数据集B（非衰减噪声）的三个SNR区间
    for i, indices in enumerate([b_snr1_indices, b_snr2_indices, b_snr3_indices]):
        for idx in indices:
            noise_idx = random.randint(0, len(noise_samples) - 1)
            selected_noise = noise_samples[noise_idx]['xdata']
            random_snr = random.uniform(snr_ranges[i][0], snr_ranges[i][1])
            processed_data[idx] = add_noise_to_sample(original_data[idx], selected_noise, random_snr, apply_decay=False)
            snr_records[idx] = random_snr
            noise_type_records[idx] = 'non-decay'  # 非衰减噪声

    # 统计各数据集和各SNR区间的样本数量
    counts = {
        'dataset_a_total': len(dataset_a_indices),
        'dataset_a_snr1': len(a_snr1_indices),
        'dataset_a_snr2': len(a_snr2_indices),
        'dataset_a_snr3': len(a_snr3_indices),
        'dataset_b_total': len(dataset_b_indices),
        'dataset_b_snr1': len(b_snr1_indices),
        'dataset_b_snr2': len(b_snr2_indices),
        'dataset_b_snr3': len(b_snr3_indices)
    }

    return processed_data, snr_records, noise_type_records, counts


def normalize_labels(labels):
    """标签归一化"""
    normalized_labels = np.zeros_like(labels, dtype=np.float32)

    for i in range(labels.shape[0]):
        for ch in range(labels.shape[1]):
            for lbl in range(labels.shape[3]):
                label_data = labels[i, ch, :, lbl]
                pos_peak = np.max(label_data)
                neg_peak = np.min(label_data)

                if pos_peak > 0:
                    label_data[label_data > 0] /= pos_peak
                if neg_peak < 0:
                    label_data[label_data < 0] /= abs(neg_peak)

                normalized_labels[i, ch, :, lbl] = label_data

    return normalized_labels


if __name__ == '__main__':
    import gc
    # 加载原始数据
    print("加载原始数据...")
    bo = np.load('data_10_28/test/double_bo_output_down_12w.npy')  # 原始数据：(30, 12, 512, 3)
    biaoqiann = np.load('data_10_28/test/double_biaoqian_filtered_output_down_12w.npy')  # 原始标签：(30, 12, 512, 2)
    full_biaoqiann = np.load('data_10_28/test/double_biaoqian_full_output_down_12w.npy')
    print(f"原始数据形状: {bo.shape}")
    print(f"原始标签形状: {biaoqiann.shape}")
    print(f"full样本总数: {full_biaoqiann.shape}")

    # 加载噪声数据
    print("加载噪声数据...")
    noise_samples = load_noise_samps(datapath=['../noise1/', '../noise1/noise_list.txt'])

    if not noise_samples:
        print("未加载到任何噪声样本，无法进行噪声增强")
    else:
        print(f"成功加载 {len(noise_samples)} 个噪声样本")

        # 核心处理：添加噪声
        print("正在对15%的原始数据添加噪声（7.5%衰减噪声，7.5%非衰减噪声）...")
        processed_data, snr_records, noise_type_records, counts = process_data_with_noise(bo, noise_samples,per=15)

       

        # 输出数量统计结果
        print("\n===== 噪声样本数量统计 =====")
        print(f"数据集A（衰减噪声）总数: {counts['dataset_a_total']}")
        print(f"  其中 SNR [5,10]: {counts['dataset_a_snr1']}")
        print(f"  其中 SNR [10,15]: {counts['dataset_a_snr2']}")
        print(f"  其中 SNR [15,20]: {counts['dataset_a_snr3']}")
        print(f"数据集B（非衰减噪声）总数: {counts['dataset_b_total']}")
        print(f"  其中 SNR [5,10]: {counts['dataset_b_snr1']}")
        print(f"  其中 SNR [10,15]: {counts['dataset_b_snr2']}")
        print(f"  其中 SNR [15,20]: {counts['dataset_b_snr3']}")
        print(f"原始样本数量: {len(snr_records) - np.sum(snr_records != -1)}")
        

        # 保存结果
        np.save('data_10_28/test/double_bo_output_down_decaynoise15_12w.npy', processed_data)
        print('processed_data',processed_data.shape)
        np.save('data_10_28/test/double_SNR_output_down_decaynoise15_12w.npy', snr_records)
        print('snr_records',len(snr_records))
        del processed_data
        del snr_records
        gc.collect()
        
         # 标签处理
        processed_labels = biaoqiann
        full_processed_labels = full_biaoqiann
        print("正在进行标签归一化...")
        normalized_labels = normalize_labels(processed_labels)
        full_normalized_labels = normalize_labels(full_processed_labels)
        
        
        final_labels = np.sum(normalized_labels, axis=-1, keepdims=True)
        np.save('data_10_28/test/double_biaoqian_filtered_output_down_decaynoise15_12w.npy', final_labels)
        print('final_labels',final_labels.shape)
        del final_labels
        gc.collect()
        
        full_final_labels = np.sum(full_normalized_labels, axis=-1, keepdims=True)
        np.save('data_10_28/test/double_biaoqian_full_output_down_decaynoise15_12w.npy', full_final_labels)
        print('full_final_labels',full_final_labels.shape)
        
        
        # np.save('data_double_73/predict/34_down_noise_types.npy', noise_type_records)
        print("\n数据处理完成并保存")

