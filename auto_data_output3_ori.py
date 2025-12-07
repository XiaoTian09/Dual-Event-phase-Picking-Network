import numpy as np
import matplotlib.pyplot as plt
import random
from scipy.stats import norm
from scipy.fft import fft
import gc

def extract_channel_data(waveform_data):
    """从三维波形数据中提取每个通道的X、Y、Z分量"""
    x_channels = []
    y_channels = []
    z_channels = []
    for i in range(0, 12):  # 假设共有12个通道
        x_channels.append(waveform_data[i, :, 0])
        y_channels.append(waveform_data[i, :, 1])
        z_channels.append(waveform_data[i, :, 2])
    return np.array(x_channels), np.array(y_channels), np.array(z_channels)


def align_and_filter_labels(event1_labels, event2_labels, event1_waveforms, event2_waveforms, shift_strategy):
    """对齐两个事件的标签并过滤被覆盖的P波，同时返回完整P波标签
    shift_strategy: 1 表示第一批偏移策略，2 表示第二批偏移策略
    """
    # 转换为numpy数组
    event1_labels = np.array(event1_labels)
    event2_labels = np.array(event2_labels)

    # 初始化结果数组 [通道数, 采样点数, 4个标签]
    result_labels = np.zeros((12, 512, 4))
    # 初始化完整P波标签数组（不进行过滤）
    full_p_labels = np.zeros((12, 512, 4))
    shift_amount = 0  # 时间偏移量
    sample_swapped = False  # 是否交换了样本顺序

    # 找出每个通道P波和S波的峰值位置
    event1_p_times = [np.argmax(np.abs(event1_labels[i, :, 0])) for i in range(12)]
    event1_s_times = [np.argmax(np.abs(event1_labels[i, :, 1])) for i in range(12)]
    event2_p_times = [np.argmax(np.abs(event2_labels[i, :, 0])) for i in range(12)]
    event2_s_times = [np.argmax(np.abs(event2_labels[i, :, 1])) for i in range(12)]

    # 计算平均P波到达时间
    mean_event1_p = np.mean(event1_p_times)
    mean_event2_p = np.mean(event2_p_times)

    # 如果第二个事件的P波先到，则交换两个事件
    if mean_event2_p < mean_event1_p:
        sample_swapped = True
        event1_labels, event2_labels = event2_labels, event1_labels
        event1_waveforms, event2_waveforms = event2_waveforms, event1_waveforms
        event1_p_times, event2_p_times = event2_p_times, event1_p_times
        event1_s_times, event2_s_times = event2_s_times, event1_s_times
        mean_event1_p, mean_event2_p = mean_event2_p, mean_event1_p

    # 计算时间差
    mean_p_diff = mean_event2_p - mean_event1_p
    mean_p_s_diff = mean_event2_p - np.mean(event1_s_times)
    mean_s_diff = np.mean(event2_s_times) - np.mean(event1_s_times)

    # 根据时间差确定偏移量（使用不同策略）
    if mean_p_diff > 80 and mean_p_s_diff > 80 and mean_s_diff > 80:
        shift_amount = 0  # 时间间隔足够，不需要偏移
    else:
        min_diff = min(mean_p_diff, mean_p_s_diff, mean_s_diff)

        # 根据策略选择不同的偏移范围
        if shift_strategy == 1:
            # 第一批策略
            if min_diff < 40:
                shift_range = (150, 200)  # 波非常接近时，较大的平移
            elif min_diff < 60:
                shift_range = (100, 150)  # 波较接近时，中等平移
            else:
                shift_range = (50, 100)  # 波稍微接近时，较小平移
        else:
            # 第二批策略
            if min_diff < 40:
                shift_range = (130, 160)
            elif min_diff < 60:
                shift_range = (90, 130)
            else:
                shift_range = (50, 80)

        shift_amount = random.randint(*shift_range)

    # 处理每个通道
    for i in range(12):
        # 移动第二个事件的P波标签
        if shift_amount != 0:
            shifted_event2_p = np.roll(event2_labels[i, :, 0], shift_amount)
            shifted_event2_p[:shift_amount] = 0  # 填充移位后空白区域为0
        else:
            shifted_event2_p = event2_labels[i, :, 0].copy()

        # 保存完整的P波标签（不移除被覆盖的P波）
        full_p_shifted_event2_p = shifted_event2_p.copy()

        # 更新P波时间点（考虑移位）
        shifted_event2_p_time = event2_p_times[i] + shift_amount
        shifted_event2_p_time = min(shifted_event2_p_time, 511)  # 确保不超出范围

        # 判断P波是否被S波覆盖
        is_p_covered = False

        # 检查P波与S波的振幅比
        if not is_p_covered:
            window_size = 20
            # 计算P波振幅
            p_start = max(0, event2_p_times[i])
            p_end = min(511, p_start + window_size)
            p_amplitudes = []

            # 计算S波振幅
            s_start = max(0, shifted_event2_p_time - window_size)
            s_end = min(511, shifted_event2_p_time + window_size)
            s_amplitudes = []

            # 对三个分量（X、Y、Z）分别计算振幅
            for comp in range(3):
                p_waveform = event2_waveforms[i, p_start:p_end, comp]
                p_amplitude = np.max(np.abs(p_waveform))
                p_amplitudes.append(p_amplitude)

                s_waveform = event1_waveforms[i, s_start:s_end, comp]
                s_amplitude = np.max(np.abs(s_waveform))
                s_amplitudes.append(s_amplitude)

            # 计算平均振幅
            avg_p_amplitude = np.mean(p_amplitudes)
            avg_s_amplitude = np.mean(s_amplitudes)

            # 如果S波振幅明显大于P波，认为P波被覆盖
            amplitude_ratio = 1.2
            if avg_s_amplitude > amplitude_ratio * avg_p_amplitude:
                is_p_covered = True

        # 如果P波被覆盖，则将标签置零（仅对过滤后的标签生效）
        if is_p_covered:
            shifted_event2_p[:] = 0

        # 同样处理S波标签
        if shift_amount != 0:
            shifted_event2_s = np.roll(event2_labels[i, :, 1], shift_amount)
            shifted_event2_s[:shift_amount] = 0
        else:
            shifted_event2_s = event2_labels[i, :, 1].copy()

        # 完整标签的S波处理
        full_p_shifted_event2_s = shifted_event2_s.copy()

        # 计算移位后的S波时间并检查是否超过512
        shifted_event2_s_time = event2_s_times[i] + shift_amount
        if shifted_event2_s_time >= 512:  # 若S波到时超过512
            shifted_event2_s[:] = 0  # 该道S波标签全为0
            full_p_shifted_event2_s[:] = 0  # 完整标签也做同样处理

        # 保存结果到过滤后的标签数组
        result_labels[i, :, 0] = event1_labels[i, :, 0]  # 第一个事件的P波标签
        result_labels[i, :, 1] = event1_labels[i, :, 1]  # 第一个事件的S波标签
        result_labels[i, :, 2] = shifted_event2_p  # 第二个事件的P波标签（可能被过滤）
        result_labels[i, :, 3] = shifted_event2_s  # 第二个事件的S波标签

        # 保存结果到完整P波标签数组
        full_p_labels[i, :, 0] = event1_labels[i, :, 0]  # 第一个事件的P波标签
        full_p_labels[i, :, 1] = event1_labels[i, :, 1]  # 第一个事件的S波标签
        full_p_labels[i, :, 2] = full_p_shifted_event2_p  # 第二个事件的完整P波标签（未过滤）
        full_p_labels[i, :, 3] = full_p_shifted_event2_s  # 第二个事件的S波标签

    # 后处理：恢复可能被错误移除的P波标签（仅对过滤后的标签生效）
    for ch in range(12):
        # 如果当前通道P波标签全为0
        if np.max(np.abs(result_labels[ch, :, 2])) == 0:
            # 获取相邻通道索引
            prev_ch = ch - 1 if ch > 0 else 0
            next_ch = ch + 1 if ch < 11 else 11

            # 检查相邻通道是否有有效的P波标签
            if np.max(np.abs(result_labels[prev_ch, :, 2])) > 0 and np.max(np.abs(result_labels[next_ch, :, 2])) > 0:
                # 恢复当前通道的P波标签
                if shift_amount != 0:
                    restored_p_label = np.roll(event2_labels[ch, :, 0], shift_amount)
                    restored_p_label[:shift_amount] = 0
                else:
                    restored_p_label = event2_labels[ch, :, 0].copy()
                result_labels[ch, :, 2] = restored_p_label

    return result_labels, full_p_labels, shift_amount, sample_swapped


def normalize_waveform(waveform):
    """归一化波形数据"""
    max_val = np.max(np.abs(waveform))
    if max_val > 0:
        return waveform / max_val
    return waveform


def apply_time_shift(waveform_data, shift_amount):
    """对波形数据应用时间偏移"""
    if shift_amount == 0:
        return waveform_data

    shifted_data = np.zeros_like(waveform_data)

    if shift_amount > 0:
        shifted_data[:, shift_amount:] = waveform_data[:, :-shift_amount]
    else:
        shift_amount = -shift_amount
        shifted_data[:, :-shift_amount] = waveform_data[:, shift_amount:]

    return shifted_data


def combine_waveforms(event1, event2, shift_amount, sample_swapped):
    """合并两个地震事件的波形数据"""
    # 如果样本被交换，则相应地调整输入
    if sample_swapped:
        event1, event2 = event2, event1

    # 提取各通道的X、Y、Z分量
    x1, y1, z1 = extract_channel_data(event1)
    x2, y2, z2 = extract_channel_data(event2)

    # 调整振幅比例，使两个事件的振幅相近
    max_amp1 = np.max([np.max(np.abs(x1)), np.max(np.abs(y1)), np.max(np.abs(z1))])
    max_amp2 = np.max([np.max(np.abs(x2)), np.max(np.abs(y2)), np.max(np.abs(z2))])

    amplitude_ratio = max_amp1 / max_amp2 if max_amp2 > 0 else 1.0

    # 缩放第二个事件的波形
    x2_scaled = x2 * amplitude_ratio * 1.2
    y2_scaled = y2 * amplitude_ratio * 1.2
    z2_scaled = z2 * amplitude_ratio * 1.2

    # # 再次检查缩放后的振幅，确保不超过第一个事件
    # scaled_max_amp2 = np.max([np.max(np.abs(x2_scaled)), np.max(np.abs(y2_scaled)), np.max(np.abs(z2_scaled))])
    # if scaled_max_amp2 > max_amp1:
    #     scale_factor = max_amp1 / scaled_max_amp2
    #     x2_scaled *= scale_factor
    #     y2_scaled *= scale_factor
    #     z2_scaled *= scale_factor

    # 对第二个事件的波形进行时间偏移
    x2_shifted = apply_time_shift(x2_scaled, shift_amount)
    y2_shifted = apply_time_shift(y2_scaled, shift_amount)
    z2_shifted = apply_time_shift(z2_scaled, shift_amount)

    # 合并两个事件的波形
    x_combined = x1 + x2_shifted
    y_combined = y1 + y2_shifted
    z_combined = z1 + z2_shifted

    # 归一化合并后的波形
    for i in range(12):
        x_combined[i] = normalize_waveform(x_combined[i])
        y_combined[i] = normalize_waveform(y_combined[i])
        z_combined[i] = normalize_waveform(z_combined[i])

    return x_combined, y_combined, z_combined


def format_waveform_output(x_data, y_data, z_data):
    """将X、Y、Z分量的波形数据格式化为所需的输出结构"""
    result = []
    num_channels = len(x_data)

    for i in range(num_channels):
        result.append([x_data[i], y_data[i], z_data[i]])

    return np.array(result)


def apply_channel_attenuation(waveform_data):
    """对波形数据的每个通道应用衰减，衰减因子在0.01到0.05之间随机生成"""
    num_channels = waveform_data.shape[1]
    num_samples = waveform_data.shape[2]

    # 创建衰减后的波形数据副本
    attenuated_data = waveform_data.copy()

    # 为每个通道生成不同的衰减因子
    for channel in range(num_channels):
        end_coeff = random.uniform(0.005, 0.01)
        # 创建衰减曲线（从1线性衰减到end_coeff）
        decay_curve = np.linspace(1.0, end_coeff, num_samples)

        # 对该通道的所有分量应用衰减
        for component in range(3):  # X, Y, Z分量
            attenuated_data[:, channel, :, component] *= decay_curve

    return attenuated_data


if __name__ == '__main__':
    # 加载1000个单事件数据（直接导入前1000个）
    '''
    ori_events = np.load('data_9_5/single_bo_single_8w.npy')  # 取前1000个事件
    ori_labels = np.load('data_9_5/single_biaoqian_single_8w.npy')  # 对应标签
    print('ori_events:',ori_events.shape)

    print('ori_labels:',ori_labels.shape)
    print(f"已加载 {len(ori_events)} 个单事件数据（前1000个）")

    num_samples = len(ori_events)
    indices = np.random.permutation(num_samples)  # 生成统一的打乱索引

    single_events = ori_events[indices]
    single_labels = ori_labels[indices]
    '''
    # 分割为两批数据（每批500个单事件）
    batch1_events = np.load('data_10_28/test/single1_bo_8w.npy')  # 第一批：10w个单事件
    batch1_labels = np.load('data_10_28/test/single1_biaoqian_8w.npy')
    batch2_events = np.load('data_10_28/test/single2_bo_8w.npy')  # 第二批：10w单事件
    batch2_labels = np.load('data_10_28/test/single2_biaoqian_8w.npy')
    
    num = int(len(batch1_events)/2)
    print('num:', num)
    print('batch1_events:', batch1_events.shape)
    print('batch1_labels:', batch1_labels.shape)
    print('batch2_events:', batch2_events.shape)
    print('batch2_labels:', batch2_labels.shape)

    # 存储两批处理结果的列表
    # 第一批（策略1）
    batch1_waveforms = []
    batch1_filtered_labels = []
    batch1_full_p_labels = []
    # 第二批（策略2）
    batch2_waveforms = []
    batch2_filtered_labels = []
    batch2_full_p_labels = []

    # --------------------------
    # 处理第一批数据（生成250个双事件）
    # --------------------------
    print("开始处理第一批数据（前500个单事件，生成250个双事件）...")
    num_batch1_pairs = num  # 500个单事件 → 250对双事件,num_batch1_pairs = 250
    for i in range(num_batch1_pairs):
        # 两两合并：第i对为 (2i, 2i+1)
        idx1 = i
        idx2 = i + num
        event1 = batch1_events[idx1]
        event2 = batch1_events[idx2]
        label1 = batch1_labels[idx1]
        label2 = batch1_labels[idx2]
        
        # 对齐标签（使用策略1的偏移范围）
        filtered_labels, full_p_labels, shift, swapped = align_and_filter_labels(
            label1, label2, event1, event2, shift_strategy=1
        )

        # 合并波形
        x_comb, y_comb, z_comb = combine_waveforms(event1, event2, shift, swapped)

        # 格式化波形并保存结果
        formatted_wave = format_waveform_output(x_comb, y_comb, z_comb)
        batch1_waveforms.append(formatted_wave)
        batch1_filtered_labels.append(filtered_labels)
        batch1_full_p_labels.append(full_p_labels)
    print("first_event:",len(batch1_waveforms))

    # --------------------------
    # 处理第二批数据（生成250个双事件）
    # --------------------------
    print("开始处理第二批数据（后500个单事件，生成250个双事件）...")
    num_batch2_pairs = num  # 500个单事件 → 250对双事件
    for i in range(num_batch2_pairs):
        # 两两合并：第i对为 (2i, 2i+1)
        idx1 = i
        idx2 = i + num
        event1 = batch2_events[idx1]
        event2 = batch2_events[idx2]
        label1 = batch2_labels[idx1]
        label2 = batch2_labels[idx2]

        # 对齐标签（使用策略2的偏移范围）
        filtered_labels, full_p_labels, shift, swapped = align_and_filter_labels(
            label1, label2, event1, event2, shift_strategy=2
        )

        # 合并波形
        x_comb, y_comb, z_comb = combine_waveforms(event1, event2, shift, swapped)

        # 格式化波形并保存结果
        formatted_wave = format_waveform_output(x_comb, y_comb, z_comb)
        batch2_waveforms.append(formatted_wave)
        batch2_filtered_labels.append(filtered_labels)
        batch2_full_p_labels.append(full_p_labels)
    print("second_event:",len(batch2_waveforms))
    # --------------------------
    # 拼接两批结果（共500个双事件）
    # --------------------------
    # 转换为numpy数组
    batch1_wave_np = np.array(batch1_waveforms)
    batch1_filtered_np = np.array(batch1_filtered_labels)
    batch1_full_p_np = np.array(batch1_full_p_labels)

    batch2_wave_np = np.array(batch2_waveforms)
    batch2_filtered_np = np.array(batch2_filtered_labels)
    batch2_full_p_np = np.array(batch2_full_p_labels)

    # 按第一个维度拼接（0轴）
    
    
    combined_filtered_labels = np.concatenate([batch1_filtered_np, batch2_filtered_np], axis=0)
    print(f"过滤标签：{combined_filtered_labels.shape}")
    np.save('data_10_28/test/double_8w_combined_filtered_labels.npy', combined_filtered_labels)
    del combined_filtered_labels
    gc.collect()
    
    
    combined_full_p_labels = np.concatenate([batch1_full_p_np, batch2_full_p_np], axis=0)
    print(f"完整P波标签：{combined_full_p_labels.shape}")
    np.save('data_10_28/test/double_8w_combined_full_p_labels.npy', combined_full_p_labels)
    del combined_full_p_labels
    gc.collect()
    

    # 调整波形数据维度（保持与原始代码一致的维度顺序）
    combined_waveforms = np.concatenate([batch1_wave_np, batch2_wave_np], axis=0)
    combined_waveforms = combined_waveforms.transpose(0, 1, 3, 2)
    #print("拼接两批结果:",combined_waveforms.shape)
    '''
    # --------------------------
    # 对15%的数据应用每道波衰减
    # --------------------------
    total_samples = combined_waveforms.shape[0]
    num_attenuated = int(total_samples * 0.15)  # 15%的数据
    print(f"\n对 {num_attenuated} 个样本（总样本的15%）应用通道衰减...")

    # 随机选择要衰减的样本索引
    attenuate_indices = np.random.choice(total_samples, num_attenuated, replace=False)

    
    # 应用衰减
    combined_waveforms[attenuate_indices] = apply_channel_attenuation(
        combined_waveforms[attenuate_indices]
    )
    '''
    # --------------------------
    # 输出信息与保存结果
    # --------------------------
    print("\n拼接后数据形状：")
    print(f"波形数据：{combined_waveforms.shape}")
    
    

    # 保存结果
    np.save('data_10_28/test/double_8w_combined_waveforms.npy', combined_waveforms)
    
    #np.save('data_9_16/double_10w_combined_full_p_labels.npy', combined_full_p_labels)

    print("\n所有数据处理完成，已保存")
