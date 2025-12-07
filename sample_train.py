# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 22:01:24 2020
用于生成训练数据

@author: Pan JiaLi
"""
from sgydata import poolup2length, read_sgy, norm_1event
import random, math
from math import sin, cos
import numpy as np
import matplotlib.pyplot as plt
import copy as cp
from scipy.stats import norm


def load_samples(filenam, event_range=[0, -1, 1]):
    with open(filenam, 'r') as f:
        lines = f.readlines()

    lines = lines[event_range[0]:event_range[1]:event_range[2]] + [
        lines[event_range[1]]];  # 索引txt事件的[event_range[0]到event_range[1]]

    samples = []
    for i in range(0, len(lines)):
        line1 = lines[i].split()  # split()将每行中的字符串按空格分割成，便于用来提取文件名与到时

        sgynam = line1[0].strip()  # strip()用于去除字符串首尾的空格字符，去除文件名的空格字符
        tt = [float(num) for num in line1[1:]];  # 跳过第一个文件名，将行中的到时从字符串变为浮点形全部提取出来
        tt = [[tt[i], tt[i + 1]] for i in range(0, len(tt), 2)]  # 将12道中的每一道p波和s波到时按顺序放在一组
        tt = [[tt[i][0] for i in range(0, len(tt))], [tt[i][1] for i in range(0, len(tt))]];  # 再将p波和s波到时按道顺序分别分成两组
        print(sgynam)  # 展示读到哪个sgy文件名
        sample_tmp = {'sgynam': sgynam, 'tp': tt[0], 'ts': tt[1], 'xdata': [], 'ydata': [],
                      'dt': 0.001}  # 将分类好的的到时和文件名存成字典
        samples.append(sample_tmp)  # 将每个循环即每个sgy的字典合并在一个列表中
    return samples


def random_uniform(rg=[[0.02, 0.1], [0.1, 0.6]]):
    idx = random.randint(0, len(rg) - 1)
    return random.uniform(rg[idx][0], rg[idx][1])


def tt2img(imgs, tt=[], trcpar=[]):
    img = imgs
    x = np.linspace(0, 511, 512)

    t1 = tt[0]
    t2 = tt[1]
    for i in range(0, len(t1), 1):
        a = t1[i] * 1000
        b = t2[i] * 1000
        y_p = norm.pdf(x, a, 3) * 2  # mu=0, sigma=1
        # 生成倒置的正态分布的概率密度函数??
        y_s = norm.pdf(x, b, 3) * 2  # 倒置的正态分??

        img.append((y_p, -y_s));

    return img;


def rotate(data=[[], [], []], angle=[0, 90, 0]):  # 旋转组件
    phi = angle[0]
    thd = angle[1]
    psi = angle[2]
    R = np.array([[cos(psi) * cos(thd), cos(thd) * sin(psi), -sin(thd)],
                  [cos(psi) * sin(phi) * sin(thd) - cos(phi) * sin(psi),
                   cos(phi) * cos(psi) + sin(phi) * sin(psi) * sin(thd), cos(thd) * sin(phi)],
                  [sin(phi) * sin(psi) + cos(phi) * cos(psi) * sin(thd),
                   cos(phi) * sin(psi) * sin(thd) - cos(psi) * sin(phi), cos(phi) * cos(thd)]])
    x1 = data[0] * R[0, 0] + data[1] * R[0, 1] + data[2] * R[0, 2]
    y1 = data[0] * R[1, 0] + data[1] * R[1, 1] + data[2] * R[1, 2]
    z1 = data[0] * R[2, 0] + data[1] * R[2, 1] + data[2] * R[2, 2]
    return [x1, y1, z1]


def ampp(data, itp, its, amp=1.2):
    data1 = []
    for ir, data_tmp in enumerate(data):
        tp_amp = np.abs(data_tmp[itp[ir]:itp[ir] + 14]).max()
        ts_amp = np.abs(data_tmp[its[ir]:its[ir] + 24]).max()
        data_tmp1 = amp_trcp_(data=data_tmp, itp=itp[ir], its=its[ir], amp=amp * ts_amp / tp_amp)
        data1.append(data_tmp1)
    return np.array(data1)


def lagrange(x0, y0, x):
    y = []
    for i in range(len(x)):
        z = x[i]
        s = 0.0
        for k in range(len(x0)):
            L = 1.0
            for j in range(len(x0)):
                if j != k:
                    L = L * (z - x0[j]) / (x0[k] - x0[j])
            s = s + L * y0[k]
        y.append(s)
    return np.array(y)


def amp_trcp(data, isc, amp=1.2, gap=20):
    nsmp = len(data)
    data1 = data.copy()
    if 0 <= isc & isc + gap <= nsmp:
        for j in range(isc + gap):
            if j < isc - gap:
                data1[j] = data1[j] * amp
            elif j < isc + gap:
                # print(j,isc,gap)
                data1[j] = data1[j] * (amp - (amp - 1) / (2.0 * gap) * (j - isc + gap))
    return data1


def amp_trcp_(data, itp, its, amp=1.2):
    data1 = amp_trcp(data=data, amp=amp, isc=(itp + 14 + its) // 2, gap=(its - itp - 14) // 2)
    return data1


def load_xdata2samples(samples, datapathnam='./path/'):
    samples1 = []
    for i, samp1 in enumerate(samples):
        samp = cp.deepcopy(samp1)  # 对samp进深拷贝，修改 samp 不会影响 samp1

        nr, nsmp, data1 = read_sgy(datapathnam + samp[
            'sgynam'])  # 按之前txt提出文件名索引读取sgy文件，nr为36即12道3分量共36行可以理解为波形的纵坐标，nsmp为sgy的采样点个数为501理解为波形的横坐标，data1则为数据本身形状是（36，501）
        # print(datapathnam + samp['sgynam'])
        data1 = [[[data1[ir][j], data1[ir + 1][j], data1[ir + 2][j]] for j in range(nsmp[0])] + [[0.0, 0.0, 0.0]] * (
                512 - nsmp[0]) for ir in range(0, nr[0], 3)]  # 将数据改成36变成12道3分量即将data1从（36，501）变为（12，512，3）形状对应上模型形状
        samp['xdata'] = np.array(data1)  # 将data1存入之前创建的字典中，这样字典里就有数据和到时以及sgy名称
        samples1.append(samp)  # 同样按sgy顺序将字典合成列表
    return samples1


def samps2xydata(samps=[], poolup=[]):
    xdata = []
    ydata = []
    for i, samp in enumerate(samps):
        tmp1, tmp2 = poolup2length(trcpar=[samp['xdata'].shape[0], samp['xdata'].shape[1]], poolup=poolup)
        # print(tmp1,tmp2)
        img = tt2img(tt=[samp['tp'], samp['ts']], trcpar=[tmp1, tmp2, 0.001, 0.00001])
        ydata.append(np.array(img))
        tmp = norm_1event(samp['xdata'])
        xdata.append(np.array(tmp))
    # print('data shape:',np.array(xdata).shape,np.array(ydata).shape)
    return np.array(xdata), np.array(ydata)


def load_sgylist(datapath=['./noise1/', './noise1/noise_list.txt'], evr=[0, -1, 1]):
    with open(datapath[1]) as f:
        lines = [i.split() for i in f.readlines()]
        nams = [i[0] for i in lines]
        nams = nams[evr[0]:evr[1]:evr[2]]
    data = []
    for i, nam in nams:
        nr, nsmp, data1 = read_sgy(datapath[0] + nam)
        data1 = [[[data1[ir][j], data1[ir + 1][j], data1[ir + 2][j]] for j in range(nsmp[0])] + [[0.0, 0.0, 0.0]] * (
                512 - nsmp[0]) for ir in range(0, nr[0], 3)]
        data1 = np.array(data1)
        data.append(data1)
    return np.array(data)


def load_test_data(datapath=['./fwdsgy/', './fwdsgy/sgylist_tpts_new.txt'], event_range=[11, -1, 1],
                   poolup=[[[1, 2], [1, 2], [1, 4], [1, 2]], [[1, 4], [1, 4], [1, 2]]]):
    samps = load_samples(datapath[1], event_range=event_range)
    samps = load_xdata2samples(samps, datapathnam=datapath[0])
    xdata, ydata = samps2xydata(samps, poolup=poolup)
    return {'xdata': xdata, 'ydata': ydata}


class Samples():
    def __init__(self, event_range=[0, -1, 1], poolup=[[[1, 2], [1, 2], [1, 4], [1, 2]], [[1, 4], [1, 4], [1, 2]]]):
        self.datapath = ['../fwdsgy/',
                         '../fwdsgy/sgylist_tpts.txt']  # 读取sgy文件名与对应的到时
        self.width = 10
        self.n = [0.1, 0.7]  # 控制波移动的随机范围，如果是[2,10]具体就是范围为p波和s波时差的10分之1到p波和s波时差的2分之1
        self.num = 30   # 控制p波移动翻多少倍，这里如果是2，则1个数据变成3个，60000=30
        self.p_amp_min_threshold = 0.3  # p波振幅最小阈值，可根据实际数据调整
        self.linear_aug_count = 0  # 统计线性衰减增广的总样本数
        self.processed_sample_count = 0  # 统计处理过的样本总数
        self.poolup = poolup;
        self.initsamp = load_samples(self.datapath[1], event_range=[0, 79,
                                                                    1])  # 读取txt里event_range内的数据，处理成按列表排列的字典（每个字典中包含sgy文件名与对应按道顺序分好的p和s波数据）
        self.initsamp = load_xdata2samples(self.initsamp, datapathnam=self.datapath[
            0])  # 按txt提取到的文件名对sgy数据进行提取，并将xdata变为（12，512，3）符合模型的形状，与到时存于同一个字典中
        # self.initsamp = aug_move_p_new(self.initsamp,self.n,self.width)#p波增广代码
        # self.load_noise_samps()
        # self.data_aug()
        # plot_p_move(self.initsamp)  # 绘图代码

        # self.load_noise_samps()
        print("sample finish......................")
        print("initsamp num:", len(self.initsamp))

    # def samples2data():
    # def samples2data_aug():

    def data_aug(self):
      self.samp_aug = []
      total_samp_tmp1 = 0
      total_samp_tmp23 = 0
      total_samp_tmp4 = 0
      samp_tmp = self.data_aug_rotate_(self.initsamp, par=[3])
      self.initsamp = samp_tmp
      
      
      with open('data_aug_log.txt', 'w', encoding='utf-8') as f:
          
          log_msg = f"rotate num: {len(self.initsamp)}\n"
          print(log_msg.strip())  
          f.write(log_msg)
          
          for i, samp in enumerate(self.initsamp):
              self.samp_aug = self.samp_aug + [samp]
              
              samp_tmp1 = self.aug_move_p_new1([samp], self.n, self.width, self.num)
              current_tmp1_len = len(samp_tmp1)  
              total_samp_tmp1 += current_tmp1_len  
              
              samp_tmp2 = self.data_aug_ampp_([samp] + samp_tmp1, par=[7])
              samp_tmp3 = self.data_aug_ampzp_([samp] + samp_tmp1, par=[7])
              current_tmp23_len = len(samp_tmp2) + len(samp_tmp3)
              total_samp_tmp23 += current_tmp23_len
              
              samp_tmp4 = self.data_aug_amp_p_linear_([samp] , par=[4])
              current_tmp4_len = len(samp_tmp4)  
              total_samp_tmp4 += current_tmp4_len  
              
              self.samp_aug = self.samp_aug + samp_tmp1 + samp_tmp2 + samp_tmp3 + samp_tmp4
          
          
          log_lines = [
              f'p_move: {total_samp_tmp1}\n',
              f'ampp:: {total_samp_tmp23}\n',
              f'p_linear: {total_samp_tmp4}\n',
              f"all num: {len(self.samp_aug)}"
          ]
          
          for line in log_lines:
              print(line.strip())
          
          f.writelines(log_lines)
          
          index = [i for i in range(len(self.samp_aug))]
          random.shuffle(index)
          self.samp_aug = [self.samp_aug[i] for i in index[0:100000]]
          
          
          final_log = [
              f'data_aug, total number of samples after aug: {len(self.samp_aug)}\n',
              f"  fuhe {self.processed_sample_count}\n",
              f"  zongshu: {self.linear_aug_count}\n"
          ]
         
          for line in final_log:
              print(line.strip())
          
          f.writelines(final_log)
          # 使用方式：在data_aug后取一个样本验证
          # self.verify_p_amp_linear(self.samp_aug[0])
          #plot_p_move(self.samp_aug)  # 绘图代码
        
    def data_aug_tilt_ps(self, samps, angle_range=[-60, -15], par=[3]):
      samps_aug = []
      
      n_aug = par[0]  
  
      for samp in samps:
          
          if n_aug > 1:
              angles = np.linspace(angle_range[0], angle_range[1], n_aug)
          else:
              
              angles = [random.uniform(angle_range[0], angle_range[1])]
  
          
          for angle_deg in angles:
              samp_tmp = cp.deepcopy(samp)
              n_traces, nsamples = samp_tmp['xdata'].shape[0], samp_tmp['xdata'].shape[1]
              dt = samp_tmp['dt']
  
              angle_rad = np.deg2rad(angle_deg)
              max_shift = int(np.tan(angle_rad) * 10)
              shifts = [int(i * max_shift / n_traces) for i in range(n_traces)]
  
              
              x_new = np.zeros_like(samp_tmp['xdata'])
              for i in range(n_traces):
                  trc = samp_tmp['xdata'][i]
                  shift = shifts[i]
                  if shift > 0:
                      x_new[i, shift:] = trc[:-shift]
                  elif shift < 0:
                      x_new[i, :shift] = trc[-shift:]
                  else:
                      x_new[i] = trc
              samp_tmp['xdata'] = x_new
  
              
              new_tp, new_ts = [], []
              for i in range(n_traces):
                  tp_new = samp_tmp['tp'][i] + shifts[i] * dt
                  ts_new = samp_tmp['ts'][i] + shifts[i] * dt
                  tp_new = max(0, min(tp_new, nsamples * dt))
                  ts_new = max(0, min(ts_new, nsamples * dt))
                  new_tp.append(tp_new)
                  new_ts.append(ts_new)
              samp_tmp['tp'] = new_tp
              samp_tmp['ts'] = new_ts
  
              samps_aug.append(samp_tmp)
  
      return samps_aug

    def samps2xydata(self):
        xdata = []
        ydata = []

        for i, samp in enumerate(self.samp_aug):
            tmp1, tmp2 = poolup2length(trcpar=[samp['xdata'].shape[0], samp['xdata'].shape[1]], poolup=self.poolup)

            img = []
            # img=[samp['tp'],samp['ts']]
            img = tt2img(img, tt=[samp['tp'], samp['ts']], trcpar=[tmp1, tmp2, 0.001, 0.00001])

            ydata.append(np.array(img))
            tmp = norm_1event(samp['xdata'])
            xdata.append(np.array(tmp))
        print('data shape:', np.array(xdata).shape, np.array(ydata).shape)
        return np.array(xdata), np.array(ydata)

    def data_aug_rotate_(self, samps, par=[5]):
        samps_aug = []
        for samp in samps:
            samp_tmp = self.data_aug_rotate(samp, par=par)
            samps_aug = samps_aug + samp_tmp
        return samps_aug

    def data_aug_rotate(self, samp, par=[5]):
        samps_aug = []
        for i1 in range(par[0]):
            angle = [random.uniform(0.0, math.pi * 2) for i in range(6)]
            # angle=np.array([0.0]*6)
            samp1 = cp.deepcopy(samp)
            data = cp.deepcopy(samp1['xdata'])
            ts = samp1['ts']
            its = [int(i2 / samp1['dt']) for i2 in ts]
            data1 = []
            for i, data_tmp in enumerate(data):
                data_tmp1 = rotate(data=[data_tmp[:its[i], 0], data_tmp[:its[i], 1], data_tmp[:its[i], 2]],
                                   angle=angle[0:3])
                data_tmp1 = [[data_tmp1[0][j], data_tmp1[1][j], data_tmp1[2][j]] for j in range(len(data_tmp1[0]))]
                data_tmp2 = rotate(data=[data_tmp[its[i]:, 0], data_tmp[its[i]:, 1], data_tmp[its[i]:, 2]],
                                   angle=angle[3:6])
                data_tmp2 = [[data_tmp2[0][j], data_tmp2[1][j], data_tmp2[2][j]] for j in range(len(data_tmp2[0]))]
                data_tmp = data_tmp1 + data_tmp2
                data1.append(data_tmp)
            samp_tmp = {'xdata': np.array(data1), 'tp': samp1['tp'], 'ts': samp1['ts'], 'dt': samp1['dt']}
            samps_aug.append(samp_tmp)
        return samps_aug

    def data_aug_ampp_(self, samps, par=[2]):
        samps_aug = []
        for samp in samps:
            samp_tmp = self.data_aug_ampp(samp, par=par)
            samps_aug = samps_aug + samp_tmp
        return samps_aug

    def data_aug_ampp(self, samp, par=[10]):
        samps = []
        for i in range(par[0]):
            tmp = random_uniform([[0.020, 0.100001], [0.4, 0.8]])  # 0.02
            itp = [int(i2 / samp['dt']) for i2 in samp['tp']]
            its = [int(i2 / samp['dt']) for i2 in samp['ts']]
            data = ampp(data=samp['xdata'], itp=itp, its=its, amp=tmp)
            samp_tmp = {'xdata': data, 'tp': cp.deepcopy(samp['tp']), 'ts': cp.deepcopy(samp['ts']), 'dt': samp['dt']}
            samps.append(samp_tmp)
        return samps

    def data_aug_ampzp(self, samp, par=[5]):
        samps_aug = []
        for i1 in range(par[0]):
            rt = random.uniform(0.6, 5.0);  # rt=10#4
            rt1 = random.uniform(0.2, 0.7)
            data = samp['xdata']
            ts = samp['ts']
            tp = samp['tp']
            its = [int(i2 / samp['dt']) for i2 in ts]
            itp = [int(i2 / samp['dt']) for i2 in tp]
            data1 = []
            for i, data_tmp in enumerate(data):
                data_tmp1 = data_tmp.copy()
                tp_amp = np.abs(data_tmp[itp[i]:itp[i] + 14, 0]).max()
                ts_amp = np.abs(data_tmp[its[i]:its[i] + 24, 0]).max()
                ts_amp1 = np.abs(data_tmp[its[i]:its[i] + 24, :]).max()
                amppr = rt * ts_amp / tp_amp
                data_tmp1[:, 0] = amp_trcp_(data=data_tmp1[:, 0], amp=amppr, itp=itp[i], its=its[i]) * ts_amp1 / max(
                    rt * ts_amp, ts_amp) * rt1
                data1.append(data_tmp1)
            samp_tmp = {'xdata': np.array(data1), 'tp': cp.deepcopy(samp['tp']), 'ts': cp.deepcopy(samp['ts']),
                        'dt': samp['dt']}
            samps_aug.append(samp_tmp)
        return samps_aug

    def data_aug_ampzp_(self, samps, par=[5]):
        samps_aug = []
        for samp in samps:
            samp_tmp = self.data_aug_ampzp(samp=samp, par=par)
            samps_aug = samps_aug + samp_tmp
        return samps_aug

    # ---------------------- 新增：p波振幅线性递减（单样本处理） ----------------------
    def data_aug_amp_p_linear(self, samp, par=[5]):
        """
        单样本的p波振幅从第1道到第12道线性减弱，仅判断第一道p波振幅是否过小
        """
        samps_aug = []
        itp = [int(t / samp['dt']) for t in samp['tp']]  # 每道p波的起始索引
        its = [int(t / samp['dt']) for t in samp['ts']]  # 每道s波的起始索引
        total_traces = samp['xdata'].shape[0]  # 总道数（12道）

        # 仅计算第一道（索引0）p波的最大振幅
        first_trc_idx = 0  # 第一道索引
        p_start = itp[first_trc_idx]
        p_end = its[first_trc_idx]
        first_p_amp = np.max(np.abs(samp['xdata'][first_trc_idx, p_start:p_end, :]))

        # 判断第一道p波振幅是否过小
        if first_p_amp < self.p_amp_min_threshold:
            return samps_aug  # 返回空列表，表示未生成增广样本

        # 振幅符合要求，进行增广处理
        self.processed_sample_count += 1  # 统计处理过的样本数

        for _ in range(par[0]):
            # 第1道振幅系数固定为1.0，第12道随机为0.05~0.15
            start_coeff = 1.0
            end_coeff = random.uniform(0.01, 0.05)  # 随机终点系数
            amp_coeffs = np.linspace(start_coeff, end_coeff, total_traces)

            # 调整p波振幅
            data_aug = cp.deepcopy(samp['xdata'])
            for trc_idx in range(total_traces):
                p_start = itp[trc_idx]
                p_end = its[trc_idx]
                data_aug[trc_idx, p_start:p_end, :] *= amp_coeffs[trc_idx]

            # 封装调整后的样本
            samp_tmp = {
                'xdata': np.array(data_aug),
                'tp': cp.deepcopy(samp['tp']),
                'ts': cp.deepcopy(samp['ts']),
                'dt': samp['dt']
            }
            samps_aug.append(samp_tmp)
            self.linear_aug_count += 1  # 统计增广样本数

        return samps_aug

    # ---------------------- 新增：p波振幅线性递减（批量样本处理） ----------------------
    def data_aug_amp_p_linear_(self, samps, par=[5]):
        """
        批量处理样本列表，对每个样本调用线性衰减函数
        :param samps: 待处理的样本列表
        :param par: [增强次数]，与单样本函数一致
        :return: 批量增强后的样本列表
        """
        samps_aug = []
        for samp in samps:
            # 对单个样本做增强，结果合并到批量列表
            samp_single_aug = self.data_aug_amp_p_linear(samp, par=par)
            samps_aug.extend(samp_single_aug)  # extend：将列表元素逐个加入
        return samps_aug

    def verify_p_amp_linear(samp):
        """验证单个样本的p波振幅是否从第1道到第12道递减"""
        itp = [int(t / samp['dt']) for t in samp['tp']]
        its = [int(t / samp['dt']) for t in samp['ts']]
        amp_list = []
        for trc_idx in range(12):
            # 计算当前道p波的最大振幅（取绝对值，避免正负抵消）
            p_amp = np.max(np.abs(samp['xdata'][trc_idx, itp[trc_idx]:its[trc_idx], :]))
            amp_list.append(p_amp)
        # 打印每道振幅，并判断是否递减
        #print("第1~12道p波振幅：", amp_list)
        #print("是否逐渐减弱：", all(amp_list[i] >= amp_list[i + 1] for i in range(11)))




    ###新加aug_p#####
    def aug_move_p_new1(self, samples, n=[2, 10], width=20, num=20):
        samps = []
        for i, samp in enumerate(samples):
            data = samp['xdata']
            dR = data.copy()
            tp = [j * 1000 for j in samp['tp']]
            ts = [j * 1000 for j in samp['ts']]
            tp_dis = list(range(len(tp)))
            tp = list(map(int, tp))
            ts = list(map(int, ts))
            length = len(data)
            min_tp = tp.index(min(tp))

            # 计算位移范围
            if tp[min_tp] - width >= 0:
                dis_min = (ts[min_tp] - tp[min_tp]) * n[0]
                dis_max = (ts[min_tp] - tp[min_tp]) * n[1]
            else:
                dis_min = 0
                dis_max = (ts[min_tp] - tp[min_tp]) / n[0]
            tp_width = [width if trace - width > 0 else trace for trace in tp]

            for j in range(num):
                dR = data.copy()
                valid = False  # 标记当前距离是否有效
                while not valid:  # 循环直到生成有效距离
                    breakout = 0
                    distance = None
                    random_num = None

                    # 生成初始距离和随机数
                    for k in range(length):
                        if k == 0:
                            good = True
                            while good:
                                distance = int(random.uniform(dis_min, dis_max))
                                random_num = random.randint(-1, 1)
                                if tp[min_tp] - distance >= 0:
                                    break
                                else:
                                    breakout += 1

                    # 检查第12道（索引11）的P波移动后与S波的时差
                    if random_num < 0:  # positive = False的情况
                        # 计算移动后的P波位置
                        moved_tp = tp[11] + distance
                        # 计算与S波的时差
                        time_diff = ts[11] - moved_tp
                        # 时差小于30则重新生成距离
                        if time_diff >= 30:
                            valid = True
                    else:
                        valid = True  # positive = True时无需检查

                # 使用有效距离进行P波移动处理
                for k in range(length):
                    positive = random_num >= 0

                    if positive:
                        p_wave = dR[k][tp[k] - tp_width[k]:ts[k] - tp_width[k]]
                        dR[k][tp[k] - distance:ts[k] - distance] = p_wave
                        tp_dis[k] = tp[k] - distance + tp_width[k]
                    else:
                        p_wave = dR[k][tp[k] - tp_width[k]:ts[k] - tp_width[k] - distance]
                        dR[k][tp[k] - tp_width[k] + distance:ts[k] - tp_width[k]] = p_wave
                        if tp[k] - tp_width[k] - distance < 20:
                            dR[k][tp[k] - tp_width[k]:tp[k] - tp_width[k] + distance] = 20
                        else:
                            dR[k][tp[k] - tp_width[k]:tp[k] - tp_width[k] + distance] = dR[k][
                                                                                        tp[k] - tp_width[
                                                                                            k] - distance:
                                                                                        tp[k] - tp_width[k]]
                        tp_dis[k] = tp[k] + distance

                tp_dis = [l / 1000 for l in tp_dis]
                samp_tmp = {'xdata': np.array(cp.deepcopy(dR)), 'tp': cp.deepcopy(tp_dis),
                            'ts': cp.deepcopy(samp['ts']), 'dt': samp['dt']}
                samps.append(samp_tmp)


            # data = np.append(data,dR)
            # print('data',np.array(samps).shape)
        samps = samps + samples  # samps为p波增广后的数据＋samples为原始数据

        return samps


def plot_ntrc(data):
    dmax = data.max()
    # print(dmax)
    for i, data1 in enumerate(data):
        plt.plot(data1[:] + i * dmax)


def plot_all(data):
    for i in range(11, 22, 1):
        plt.figure()
        plot_ntrc(data[i][:, :, :])


def plot_ntrc1(data, tt):
    dmax = data.max()
    tp = tt[0]
    ts = tt[1]
    # print(dmax)
    for i, data1 in enumerate(data):
        plt.plot(data1[:] + i * dmax)
        # print(tp[i],ts[i])
        plt.plot(tp[i], i * dmax, '.k')
        plt.plot(ts[i], i * dmax, '.k')


# 为数据集中的每一项数据生成独立的图表
def plot_all1(data, ydata):
    for i in range(0, len(data), 1):
        plt.figure()
        itp = [np.where(j == np.max(j))[0][0] for j in ydata[i, :, :, 0]]
        its = [np.where(j == np.max(j))[0][0] for j in ydata[i, :, :, 1]]
        plot_ntrc1(data[i][:, :, :], tt=[itp, its])


def plot_p_move(sample):
    alldata = []
    for i, data1 in enumerate(sample):
        data = data1['xdata']
        # o = data1['sgynam']
        dmax = data.max()

        data = np.array([item / dmax for item in data])

        for j, data1 in enumerate(data):
            plt.plot(data1[:] + j,  color='black')

        plt.savefig(f'./imgs/SNR/Filter_{i}.png')
        plt.close('all')
        # plt.show()
        alldata.append(data)
        # print('data1.shape', data.shape)
    print('alldata', np.array(alldata).shape)
    # np.save('../stage14/yuanshi_bo.npy', alldata)


if __name__ == '__main__':

    poolup = [[[1, 2], [2, 2], [1, 4], [2, 2]], [[2, 2], [1, 4], [2, 2], [1, 2]]]
    samples = Samples(poolup)
    samples.data_aug()
    print('samples.data_aug()')
    xdata, ydata = samples.samps2xydata()
    print('samples.samps2xydata()')
    ydata = ydata.transpose(0, 1, 3, 2)
    print('ydata.transpose(0, 1, 3, 2)')
    np.save('data_10_28/val/single1_bo_2w.npy', xdata)
    np.save('data_10_28/val/single1_biaoqian_2w.npy', ydata)
    


