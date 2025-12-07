# -*- coding: utf-8 -*-
"""
Created on Sun Nov 26 12:13:53 2023

@author: Pan JiaLi
"""
from datetime import datetime
import scipy.io as sio
import tensorflow as tf

from keras import layers, optimizers, datasets, Sequential, callbacks, losses
import os
import numpy as np
from tensorflow.keras.optimizers import Adam
# from focal_loss import BinaryFocalLoss
#from tensorflow.sklearn.model_selection import train_test_split
os.environ['CUDA_VISIBLE_DEVICES'] = '1'


def train_test_split(X, y, test_size=0.2, shuffle=True, random_state=None):
    """
    手动实现数据集划分功能
    :param X: 特征数据（输入）
    :param y: 标签数据（输出）
    :param test_size: 验证集比例（默认0.2）
    :param shuffle: 是否打乱数据（默认True）
    :param random_state: 随机种子（保证结果可复现）
    :return: 划分后的训练集和验证集（X_train, X_test, y_train, y_test）
    """
    # 设置随机种子（保证每次划分结果一致）
    if random_state is not None:
        np.random.seed(random_state)

    # 获取样本数量
    n_samples = X.shape[0]
    # 计算验证集样本数
    n_test = int(n_samples * test_size)

    # 生成索引并打乱
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    # 分割索引
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    # 划分数据集
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    return X_train, X_test, y_train, y_test

class FCNloca(object):
    # 760 1000
    def __init__(self, img_rows=5000, img_cols=1):
        # def __init__(self, img_rows=758, img_cols=1001):

        self.img_rows = img_rows
        self.img_cols = img_cols

    # 褕鈹愋?褎鈺曅貉喰ㄐ垦呅拘勨暃袥褏袩楔褖袟袩褟鈺澬樠勨暎携褏袩谢褏鈻捫喰愋费忊暆袡
    def datain(self):  # 褑鈹傂惭呪暅胁褏孝袦褖谢楔褑笑锌褏袠袞褏鈺曅撗壭椦嗏晳袪褎鈺溞澭団暅芯
        # 691 760 1000
        # wave_train = sio.loadmat(r'../demofile/data.mat')['data'].reshape((50, 758, 1001, 1))
        # wave_train = sio.loadmat('./data/data.mat')['data']
        # loca_train = sio.loadmat('./data/data1.mat')['data']
        #wave_train = np.load('data_73/34_down_bo_30000_noise.npy')  # (2500, 12, 512, 3)
        #loca_train = np.load('data_73/34_down_biaoqian_30000_noise.npy')  # (2500, 12, 512, 2)
        #wave_train = np.load('data_9_16/all_bo_15w_badtrace30%_final.npy')  # (2500, 12, 512, 3)
        #loca_train = np.load('data_9_16/all_biaoqian_15w_badtrace30%_final.npy')  # (2500, 12, 512, 2)
        #wave_train = np.load('data_9_16/double_bo_15w_badtrace30%_final.npy')  # (2500, 12, 512, 3)
        #loca_train = np.load('data_9_16/double_biaoqian_15w_badtrace30%_final.npy')  # (2500, 12, 512, 2)
        wave_train = np.load('data_9_16/double_bo_15w_badtrace30%_final.npy')  # (2500, 12, 512, 3)
        loca_train = np.load('data_9_16/double_biaoqian_15w_badtrace30%_final.npy')  # (2500, 12, 512, 2)
        # 获取样本数量
        # num_samples = wave_train.shape[0]

        # 生成随机索引
        # indices = np.random.permutation(num_samples)

        # 使用随机索引打乱数据集
        # wave_train_shuffled = wave_train[indices][:9500]
        # loca_train_shuffled = loca_train[indices][:9500]

        # np.save('self_data/wave_train_shuffled.npy', wave_train_shuffled)

        # np.save('self_data/loca_train_shuffled.npy',loca_train_shuffled)

        return wave_train, loca_train

    def get_network(self):
        model = Sequential([

            layers.Conv2D(32, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Conv2D(32, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.MaxPooling2D(pool_size=4, padding='same'),


            layers.Conv2D(64, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Conv2D(64, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            # layers.MaxPool1D(pool_size=5, padding='same'),

            layers.Conv2D(128, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            # layers.MaxPool1D(pool_size=2, padding='same'),
            layers.Conv2D(128, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.MaxPooling2D(pool_size=1, padding='same'),

            layers.Conv2D(256, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            # layers.MaxPool1D(pool_size=2, padding='same'),
            layers.Conv2D(256, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            # layers.Dropout(0.3),
            # layers.MaxPool1D(pool_size=2, padding='same'),

            layers.Conv2D(512, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Conv2D(512, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Dropout(0.3),
            layers.MaxPooling2D(pool_size=1, padding='same'),

            layers.Conv2D(512, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Conv2D(256, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.UpSampling2D(size=2),

            layers.Conv2D(128, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Conv2D(64, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),

            layers.UpSampling2D(size=1),

            layers.Conv2D(32, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Conv2D(32, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),

            # layers.UpSampling1D(size=2),

            layers.Conv2D(8, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Conv2D(8, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.UpSampling2D(size=2),
            layers.Conv2D(1, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            layers.Conv2D(1, kernel_size=3, padding='same', activation=tf.nn.tanh, kernel_initializer='he_uniform'),
            # layers.UpSampling1D(size=2),

            layers.Conv2D(1, kernel_size=3, padding='same', activation='tanh')

        ])

        return model

    import numpy as np


    def train(self, batch_size1, epochs1, learning_rate1):
        print("loading data")
        wave_train, loca_train = self.datain()
        print(wave_train.shape)
        print(loca_train.shape)
        print("loading data done")
        model = self.get_network()

        print("got network")
        # model.summary()
        train_data, val_data, train_labels, val_labels = train_test_split(wave_train, loca_train, test_size=0.2
                                                                           ,shuffle=True, random_state=42)
        np.save('val_data_.npy', val_data)
        np.save('val_labels.npy',val_labels)
        print('ok!!!')
        # train_data, test_data, train_labels, test_labels = train_test_split(train_data, train_labels, test_size=0.15,
        #                                                                     )
        # print(train_data.shape, test_data.shape, train_labels.shape, test_labels.shape )

        # filename = f"./modle/modle_{batch_size1}_{epochs1}_{learning_rate1}.hdf5"
        filename = f"./modle/modle1_{batch_size1}_{epochs1}_{learning_rate1}_single_double_badtrace_9_16_double_new.hdf5"
        # model.compile(optimizers.Adam(learning_rate=learning_rate1), loss='mse', metrics=['accuracy'])
        model.compile(optimizer=Adam(learning_rate=learning_rate1), loss='mse', metrics=['accuracy'])

        # model_checkpoint = callbacks.ModelCheckpoint('filename.hdf5', monitor='val_loss', verbose=1, save_best_only=True)
        model_checkpoint = callbacks.ModelCheckpoint(filename, monitor='val_loss', verbose=1, save_best_only=True)
        # хЬицпПф╕кepochхРОф┐ЭхнШцибхЮЛхИ?filepath

        print('Fitting model...')
        hist = model.fit(train_data, train_labels,
                 batch_size=batch_size1,
                 epochs=epochs1,
                 verbose=1,
                 validation_data=(val_data, val_labels),
                 shuffle=True,
                 callbacks=[model_checkpoint])
        with open(f'./res/res_{batch_size1}_{epochs1}_{learning_rate1}_9_16_doublenew_loss.txt', 'w') as file:
            file.write('Epoch\tTrain_Loss\tTrain_Acc\tTest_Loss\tTest_Acc\n')
            for i, (train_loss, train_acc, test_loss, test_acc) in enumerate(
                    zip(hist.history['loss'], hist.history['accuracy'], hist.history['val_loss'],
                        hist.history['val_accuracy'])):
                file.write(
                    '{}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\n'.format(i + 1, train_loss, train_acc, test_loss, test_acc))


# def train():
#     fcnloca = FCNloca()
#     fcnloca.train()

if __name__ == '__main__':
    fcnloca = FCNloca()
    batch_size = [32]
    # epochs = [70,100,200,250,280,300]
    epochs = [200]
    learning_rate = [0.0002]
    for i in range(len(batch_size)):
        for j in range(len(epochs)):
            for k in range(len(learning_rate)):
                print(batch_size[i], epochs[j], learning_rate[k])
                fcnloca.train(batch_size[i], epochs[j], learning_rate[k])
                # model2(batch_size[i], epochs[j], learning_rate[k], x_train, y_train, x_test, y_test)
                print("-------------------------------")
    # fcnloca.train()
    # print("h")