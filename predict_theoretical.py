# -*- coding: utf-8 -*-
# @Author  : Pan JiaLi
# @FileName: predict_theoretical.py
# @action  :
# @Time    : 2025/7/12 16:58
"""
@author:
    Xiong Zhang
    East China University of Technology (ECUT)
    2021/07/21
"""
import tensorflow as tf

import os
import matplotlib.pyplot as plt

os.environ['CUDA_VISIBLE_DEVICES'] = '1'




from keras.models import load_model
# import sacdata
import scipy.io as sio
import numpy as np


def weighted_binary_crossentropy(self, target, output):
    # transform back to logits
    _epsilon = tf.convert_to_tensor(tf.keras.backend.epsilon(), output.dtype.base_dtype)
    output = tf.clip_by_value(output, _epsilon, 1 - _epsilon)
    output = tf.math.log(output / (1 - output))
    loss = tf.nn.weighted_cross_entropy_with_logits(labels=target, logits=output, pos_weight=2)
    return tf.reduce_mean(loss, axis=-1)


def predict(data, batch_size1, epochs1, learning_rate1):
    print('load testing samples.')  # 加载测试样本
    # wave_test = np.load('sample_4.npy')
    wave_test = data
    print('save true labels (true location images).')  # 保存真实标签（真实位置图像）

    print('load trained network model.')  # 加荷训练网络模型
    model = load_model(f'./modle/modle1_32_200_0.0002_single_double_badtrace_9_16_double.hdf5')

    print('location pre  diction.')  # 位置预测
    loca_predict = model.predict(wave_test, batch_size=8, verbose=1)
   
    print('tp_test1 shape:', loca_predict.shape)  # 确认输出为 (num, 12, 512)
    print('end predict')



    return loca_predict


if __name__ == '__main__':
    from scipy.io import loadmat

    # 命令行接口
    # parser = argparse.ArgumentParser(description='单事件预测脚本')
    # parser.add_argument('--wave', required=True, help='波形数据路径 (.npy)')
    # parser.add_argument('--labels', required=True, help='标签数据路径 (.npy)')
    # parser.add_argument('--output', default="single_event_results", help='输出目录')
    # args = parser.parse_args()

    # # 验证输入文件
    # for path in [args.wave, args.labels]:
    #     if not os.path.exists(path):
    #         raise FileNotFoundError(f"输入文件不存在: {path}")

    # ——————————————————————————————————————————————————————————

    # wave_train = np.load('SNR_data/bo_noise_with_snr_ranges.npy')  # 真实波
    wave_train = np.load('val_data_.npy')

    print('wave_train', wave_train.shape)
    # print(len(wave_train))

    # predict(wave_train)
    batch_size = [32]
    epochs = [250]
    learning_rate = [0.0002]
    with open('./res/res_ratio.txt', 'w') as file:
        file.write('batch_size\tepochs\tlearning_rate\tratio\n')
    for i in range(len(batch_size)):
        for j in range(len(epochs)):
            for k in range(len(learning_rate)):
                print(batch_size[i], epochs[j], learning_rate[k])
                loca_predict = predict(wave_train, batch_size[i], epochs[j], learning_rate[k])

    # 保存预测结果到指定目录
    
    np.save('val_pre_label.npy',loca_predict)

    print(f'预测结果已保存,形状为{ loca_predict.shape}')

