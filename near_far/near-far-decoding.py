#!/usr/bin/env python
# coding: utf-8

# # Theoretical numerical validation of convolutional coded Poisson receivers - near-far SIC decoding
# 使用regular degree distribution，驗證不同convoluted window的大小(2,3,4)對percolation threshold的影響。

# In[1]:


import os
import sys
import csv
import string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm


# In[2]:


#plt.rcParams['text.usetex'] = True


# ## 1. Parameters of recurrence and plotting

# In[3]:


#d = 4
#K = 10 # number of class of recievers
#ITER_TIMES = 200000*K
eta = 0.5
a = 0.5 # please fix a=0.5. we only care about it
G_range2 = np.arange(0.5,2.0001,0.0001)  # 此處的G相當於LDPC中delta的地位, 2-fold ALOHA
G_tick2 = np.arange(0.5,2.1,0.1)
G_range3 = np.arange(0.5,3.0001,0.0001)  # 此處的G相當於LDPC中delta的地位, 3-fold ALOHA
G_tick3 = np.arange(0.5,3.1,0.5)
SAVE_CONVENTIONAL = True


# In[4]:


d = int(sys.argv[1])
K = int(sys.argv[2])
ITER_TIMES = 50000*K


# In[5]:


plot_dir = "./theoretical/"
plot_dir2 = "./theoretical/near-far_plot/w=2_d" + str(d) + '/' # w=2
plot_dir3 = "./theoretical/near-far_plot/w=3_d" + str(d) + '/' # w=3
plot_dir4 = "./theoretical/near-far_plot/w=4_d" + str(d) + '/' # w=4
plot_conv = "./theoretical/near-far_plot/conventional/"
data_dir2 = "./theoretical/near-far_data/w=2_d" + str(d) + '/'
data_dir3 = "./theoretical/near-far_data/w=3_d" + str(d) + '/'
data_dir4 = "./theoretical/near-far_data/w=4_d" + str(d) + '/'
data_conv = "./theoretical/near-far_data/conventional/"
thrs_dir = "./theoretical/threshold/"
if not os.path.exists(plot_dir2) : os.makedirs(plot_dir2)
if not os.path.exists(plot_dir3) : os.makedirs(plot_dir3)
if not os.path.exists(plot_dir4) : os.makedirs(plot_dir4)
if not os.path.exists(plot_conv) : os.makedirs(plot_conv)
if not os.path.exists(data_dir2) : os.makedirs(data_dir2)
if not os.path.exists(data_dir3) : os.makedirs(data_dir3)
if not os.path.exists(data_dir4) : os.makedirs(data_dir4)
if not os.path.exists(data_conv) : os.makedirs(data_conv)
if not os.path.exists(thrs_dir) : os.makedirs(thrs_dir)


# ## 2. Generating functions of degree distribution

# ### (1) The success probability function of near-far decoding

# In[6]:


def P_suc_DA2(rho):
    return np.exp(-rho) * (1 + 2 * a * (1 - a) * rho)


# ### (2) Regular degree distribution

# In[7]:


def lambda_(z):
    return np.power(z,d-1)


# ## 3. Recurence relations 

# ### (1) Window size $w=2$
# $$q_1^{(i+1)}=\lambda\big(1-(1-\eta)P_\text{suc}(G\Lambda'(1)(1-\eta)q_1^{(i)})-\eta P_\text{suc}(G\Lambda'(1)(\eta q_1^{(i)}+(1-\eta)q_2^{(i)}))\big)$$
# $$q_k^{(i+1)}=\lambda\big(1-(1-\eta)P_\text{suc}(G\Lambda'(1)(\eta q_{k-1}^{(i)}+(1-\eta)q_k^{(i)}))-\eta P_\text{suc}(G\Lambda'(1)(\eta q_k^{(i)}+(1-\eta)q_{k+1}^{(i)}))\big)$$
# $$q_{K-1}^{(i+1)}=\lambda\big(1-(1-\eta)P_\text{suc}(G\Lambda'(1)(\eta q_{K-2}^{(i)}+(1-\eta)q_{K-1}^{(i)}))-\eta P_\text{suc}(G\Lambda'(1)\eta q_{K-1}^{(i)})\big)$$

# In[8]:


q_lines_2A = [] # 2-fold ALOHA 此處的q_k相當於過去的beta，至於alpha則相當於p_k，但此時我們不計較
iter_K_2A = [] # 迭代次數隨G而變的情形
for G in tqdm(G_range2): # G取值範圍
    q_G_i = [[1] * K] # 對當前這個G值與所有class k而言,q的initial condition為q^{(0)}_k=1
    for i in range(0,ITER_TIMES): # 每一點迭代至多幾次
        q_G_i_k = [] # 逐個class討論
        for k in range(0, K-1): # q共K條線, paper上的下標1代表此處的index k=0
            if (k==0): # 第一個class
                new_q = lambda_(1 - (1-eta)*P_suc_DA2(G*d*(1-eta)*q_G_i[i][0]) - \
                                eta*P_suc_DA2(G*d*(eta*q_G_i[i][0] + (1-eta)*q_G_i[i][1])))
            elif (k==K-2): # 第K-1個class
                new_q = lambda_(1 - (1-eta)*P_suc_DA2(G*d*(eta*q_G_i[i][K-3]+(1-eta)*q_G_i[i][K-2])) - \
                                eta*P_suc_DA2(G*d*eta*q_G_i[i][K-2]))
            else: # 其他的class
                new_q = lambda_(1 - (1-eta)*P_suc_DA2(G*d*(eta*q_G_i[i][k-1] + (1-eta)*q_G_i[i][k])) - 
                                eta*P_suc_DA2(G*d*(eta*q_G_i[i][k] + (1-eta)*q_G_i[i][k+1])))
            q_G_i_k.append(new_q) # 將所有class加到當前G值迭代的向量裡面     
        
        diff_q = []
        for x,y in zip(q_G_i[-1], q_G_i_k):
            diff_q.append(abs(x-y))
        if (all(d <= 1e-8 for d in diff_q)):
            break
            
        q_G_i.append(q_G_i_k)

    iter_K_2A.append(i)
    q_lines_2A.append(q_G_i[-1])
    
q_lines_2A = np.array(q_lines_2A).transpose()


# 繪製迭代次數與$G$值的關係圖

# In[9]:


fig = plt.figure(figsize=(6.4,4.8), dpi=200)
plt.xticks(G_tick2) # 設定刻度
plt.grid(color = 'blue', linestyle = '-', linewidth = 1) # 設定網格
plt.title('Iteration times (near-far, ' + r'$w=2$' + ')', fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("count") # y軸標題
plt.plot(G_range2, iter_K_2A, '--')
x = G_range2[iter_K_2A.index(max(iter_K_2A))]
y = max(iter_K_2A)
plt.annotate('(' + str(x)[0:6] + ',' + str(y) + ')', (x,y))
plt.savefig(plot_dir2 + 'iteration_times_near-far' + '_K=' + str(K) + '_d=' + str(d) + \
            '_convolutional.png')
#plt.show()


# 儲存紀錄

# In[10]:


l=1
for lines in q_lines_2A:
    dict = {'G': G_range2, 'q': lines}
    df = pd.DataFrame(dict)
    df.to_csv(data_dir2 + 'near-far-q_K=' + str(K) + '_' + str(l) + '.csv')
    l= l + 1


# ### (2) Window size $w=3$

# In[11]:


q_lines_2A3 = [] # 2-fold ALOHA 此處的q_k相當於過去的beta，至於alpha則相當於p_k，但此時我們不計較
iter_K_2A = [] # 迭代次數隨G而變的情形
for G in tqdm(G_range2): # G取值範圍
    q_G_i = [[1] * K] # 對當前這個G值與所有class k而言,q的initial condition為q^{(0)}_k=1
    for i in range(0,ITER_TIMES): # 每一點迭代至多幾次
        q_G_i_k = [] # 逐個class討論
        for k in range(0, K-2): # q共K條線, paper上的下標1代表此處的index k=0
            if (k==0): # 第一個class
                new_q = lambda_(1-(1/3)*P_suc_DA2((1/3)*G*d*q_G_i[i][0])\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][0]+q_G_i[i][1]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2])))
            elif (k==1):
                new_q = lambda_(1-(1/3)*P_suc_DA2((1/3)*(G*d*q_G_i[i][0]+q_G_i[i][1]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3])))
            elif (k==K-4):
                new_q = lambda_(1-(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][K-5]+q_G_i[i][K-4]+q_G_i[i][K-3]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][K-4]+q_G_i[i][K-3])))
            elif (k==K-3): # 第K-1個class
                new_q = lambda_(1-(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][K-5]+q_G_i[i][K-4]+q_G_i[i][K-3]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][K-4]+q_G_i[i][K-3]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][K-3])))
            else: # 其他的class
                new_q = lambda_(1-(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][k-2]+q_G_i[i][k-1]+q_G_i[i][k]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][k-1]+q_G_i[i][k]+q_G_i[i][k+1]))\
                                 -(1/3)*P_suc_DA2((1/3)*G*d*(q_G_i[i][k]+q_G_i[i][k+1]+q_G_i[i][k+2])))
            q_G_i_k.append(new_q) # 將所有class加到當前G值迭代的向量裡面     
        
        diff_q = []
        for x,y in zip(q_G_i[-1], q_G_i_k):
            diff_q.append(abs(x-y))
        if (all(d <= 1e-8 for d in diff_q)):
            break
            
        q_G_i.append(q_G_i_k)

    iter_K_2A.append(i)
    q_lines_2A3.append(q_G_i[-1])
    
q_lines_2A3 = np.array(q_lines_2A3).transpose()


# In[12]:


fig = plt.figure(figsize=(6.4,4.8), dpi=200)
plt.xticks(G_tick2) # 設定刻度
plt.grid(color = 'blue', linestyle = '-', linewidth = 1) # 設定網格
plt.title('Iteration times (near-far, ' + r'$w=3$' + ')', fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("count") # y軸標題
plt.plot(G_range2, iter_K_2A, '--')
x = G_range2[iter_K_2A.index(max(iter_K_2A))]
y = max(iter_K_2A)
plt.annotate('(' + str(x)[0:6] + ',' + str(y) + ')', (x,y))
plt.savefig(plot_dir3 + 'iteration_times_near-far' + '_K=' + str(K) + '_d=' + str(d) + \
            '_convolutional.png')
#plt.show()


# In[13]:


l=1
for lines in q_lines_2A3:
    dict = {'G': G_range2, 'q': lines}
    df = pd.DataFrame(dict)
    df.to_csv(data_dir3 + 'near-far-q_K=' + str(K) + '_' + str(l) + '.csv')
    l= l + 1


# ### (3) Window size $w=4$

# In[14]:


q_lines_2A4 = [] # 2-fold ALOHA 此處的q_k相當於過去的beta，至於alpha則相當於p_k，但此時我們不計較
iter_K_2A = [] # 迭代次數隨G而變的情形
for G in tqdm(G_range2): # G取值範圍
    q_G_i = [[1] * K] # 對當前這個G值與所有class k而言,q的initial condition為q^{(0)}_k=1
    for i in range(0,ITER_TIMES): # 每一點迭代至多幾次
        q_G_i_k = [] # 逐個class討論
        for k in range(0, K-3): # q共K條線, paper上的下標1代表此處的index k=0
            if (k==0): # 第一個class
                new_q = lambda_(1-(1/4)*P_suc_DA2((1/4)*G*d*q_G_i[i][0])\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3])))
            elif (k==1):
                new_q = lambda_(1-(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3]+q_G_i[i][4])))
            elif (k==2):
                new_q = lambda_(1-(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3]+q_G_i[i][4]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][2]+q_G_i[i][3]+q_G_i[i][4]+q_G_i[i][5])))
            elif (k==K-6):
                new_q = lambda_(1-(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-9]+q_G_i[i][K-8]+q_G_i[i][K-7]+q_G_i[i][K-6]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-8]+q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4])))
            elif (k==K-5):
                new_q = lambda_(1-(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-8]+q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-5]+q_G_i[i][K-4])))
            elif (k==K-4): # 第K-1個class
                new_q = lambda_(1-(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-5]+q_G_i[i][K-4]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][K-4])))
            else: # 其他的class
                new_q = lambda_(1-(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][k-3]+q_G_i[i][k-2]+q_G_i[i][k-1]+q_G_i[i][k]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][k-2]+q_G_i[i][k-1]+q_G_i[i][k]+q_G_i[i][k+1]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][k-1]+q_G_i[i][k]+q_G_i[i][k+1]+q_G_i[i][k+2]))\
                                 -(1/4)*P_suc_DA2((1/4)*G*d*(q_G_i[i][k]+q_G_i[i][k+1]+q_G_i[i][k+2]+q_G_i[i][k+3])))
            q_G_i_k.append(new_q) # 將所有class加到當前G值迭代的向量裡面     
        
        diff_q = []
        for x,y in zip(q_G_i[-1], q_G_i_k):
            diff_q.append(abs(x-y))
        if (all(d <= 1e-8 for d in diff_q)):
            break
            
        q_G_i.append(q_G_i_k)

    iter_K_2A.append(i)
    q_lines_2A4.append(q_G_i[-1])
    
q_lines_2A4 = np.array(q_lines_2A4).transpose()


# In[15]:


fig = plt.figure(figsize=(6.4,4.8), dpi=200)
plt.xticks(G_tick2) # 設定刻度
plt.grid(color = 'blue', linestyle = '-', linewidth = 1) # 設定網格
plt.title('Iteration times (near-far, ' + r'$w=4$' + ')', fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("count") # y軸標題
plt.plot(G_range2, iter_K_2A, '--')
x = G_range2[iter_K_2A.index(max(iter_K_2A))]
y = max(iter_K_2A)
plt.annotate('(' + str(x)[0:6] + ',' + str(y) + ')', (x,y))
plt.savefig(plot_dir4 + 'iteration_times_near-far' + '_K=' + str(K) + '_d=' + str(d) + \
            '_convolutional.png')
#plt.show()


# In[16]:


l=1
for lines in q_lines_2A4:
    dict = {'G': G_range2, 'q': lines}
    df = pd.DataFrame(dict)
    df.to_csv(data_dir4 + 'near-far-q_K=' + str(K) + '_' + str(l) + '.csv')
    l= l + 1


# ### (4) 對照組：conventional
# 
# Recall that for the original coded Poisson receivers with one class of users and one class of receivers, we have
# $$q^{(i+1)}=\lambda\big(1-P_\text{suc}(q^{(i)}G\Lambda'(1))\big)$$
# $$q^{(0)}=1$$

# In[20]:


q_lines_con_2A = [] # 2-fold
iter_K_2A = []
if (SAVE_CONVENTIONAL == True):
    for G in tqdm(G_range2): # G取值範圍
        q_G_con = [1] # initial condition
        for i in range(1,ITER_TIMES): # 每一點迭代1000次     
            new_q = lambda_((1 - P_suc_DA2(q_G_con[i-1]*G*d)))
            if (abs(q_G_con[-1] - new_q) <= 1e-8):
                break
            q_G_con.append(new_q)
            
        iter_K_2A.append(i)
        q_lines_con_2A.append(q_G_con[-1])
        
    
    fig = plt.figure(figsize=(8,6), dpi=200)
    plt.xticks(G_tick2) # 設定刻度
    plt.grid(color = 'blue', linestyle = '-', linewidth = 1) # 設定網格
    plt.title('Iteration times (near-far, conventional)', fontsize = 14) # 標題
    plt.xlabel(r'$G$') # x軸標題
    plt.ylabel("count") # y軸標題
    plt.plot(G_range2, iter_K_2A, '--')
    x = G_range2[iter_K_2A.index(max(iter_K_2A))]
    y = max(iter_K_2A)
    plt.annotate('(' + str(x)[0:6] + ',' + str(y) + ')', (x,y))
    plt.savefig(plot_conv + 'iteration_times_2A' + '_K=' + str(K) + \
                '_d=' + str(d) + '_conventional.png')
    #plt.show()
    
    dict = {'G': G_range2, 'q': q_lines_con_2A}         
    df = pd.DataFrame(dict)
    df.to_csv(data_conv + 'near-far-conventional' + '.csv')


# ## 4. Plotting

# In[21]:


if (K<10):
    q_range = list(range(0,K-1))
elif (K==10):
    q_range = [0,1,2,3,4]
else:
    q_range = [0, int(K/10)-1, int(2*K/10)-1, int(3*K/10)-1, int(4*K/10)-1, int(K/2)-1]


# In[22]:


col_list = ["G", "q"]
df = pd.read_csv(data_conv + 'near-far-conventional' + '.csv', usecols=col_list)
q_lines_con_2A = list(df["q"])


# ### (1) window size $w=2$

# In[23]:


fig = plt.figure(figsize=(8,6), dpi=200)

plt.xticks(G_tick2) # 設定刻度
plt.grid(color = 'blue', linestyle = '--', linewidth = 1) # 設定網格
plt.title('CCPRs (near-far SIC decoding), ' + r'$w=2$' + '\n' + \
          r'$\lim_{i\to\infty}q_k^{(i)}$' + ' (theoretical, ' + r', d=' + 
          str(d) + r', $K=$' + str(K) + ')', 
          fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("probability.") # y軸標題

colormap = plt.cm.gist_ncar # 顏色輪流出現
    
lines = []
    
conventional_line = plt.plot(G_range2, q_lines_con_2A, '--')
for l in q_range:
    line = plt.plot(G_range2, q_lines_2A[l], '-')
    lines.append(r'$k=$' + str(l+1))
lines.insert(0, 'conventional')
plt.legend(lines)
    
plt.savefig(plot_dir2 + 'near-far_q_K=' + str(K) + '_d=' + str(d) + '_theoretical.png')
#plt.show()


# ### (2) window size $w=3$

# In[24]:


fig = plt.figure(figsize=(8,6), dpi=200)

plt.xticks(G_tick2) # 設定刻度
plt.grid(color = 'blue', linestyle = '--', linewidth = 1) # 設定網格
plt.title('CCPRs (near-far SIC decoding), ' + r'$w=3$' + '\n' + \
          r'$\lim_{i\to\infty}q_k^{(i)}$' + ' (theoretical, ' + r', d=' + 
          str(d) + r', $K=$' + str(K) + ')', 
          fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("probability.") # y軸標題

colormap = plt.cm.gist_ncar # 顏色輪流出現
    
lines = []
    
conventional_line = plt.plot(G_range2, q_lines_con_2A, '--')
for l in q_range:
    line = plt.plot(G_range2, q_lines_2A3[l], '-')
    lines.append(r'$k=$' + str(l+1))
lines.insert(0, 'conventional')
plt.legend(lines)
    
plt.savefig(plot_dir3 + 'near-far_q_K=' + str(K) + '_d=' + str(d) + '_theoretical.png')
#plt.show()


# ### (3) window size $w=4$

# In[25]:


fig = plt.figure(figsize=(8,6), dpi=200)

plt.xticks(G_tick2) # 設定刻度
plt.grid(color = 'blue', linestyle = '--', linewidth = 1) # 設定網格
plt.title('CCPRs (near-far SIC decoding), ' + r'$w=4$' + '\n' + \
          r'$\lim_{i\to\infty}q_k^{(i)}$' + ' (theoretical, ' + r', d=' + 
          str(d) + r', $K=$' + str(K) + ')', 
          fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("probability.") # y軸標題

colormap = plt.cm.gist_ncar # 顏色輪流出現
    
lines = []
    
conventional_line = plt.plot(G_range2, q_lines_con_2A, '--')
for l in q_range:
    line = plt.plot(G_range2, q_lines_2A4[l], '-')
    lines.append(r'$k=$' + str(l+1))
lines.insert(0, 'conventional')
plt.legend(lines)
    
plt.savefig(plot_dir4 + 'near-far_q_K=' + str(K) + '_d=' + str(d) + '_theoretical.png')
#plt.show()


# ## 5. Percolation Threshold

# In[26]:


def find_threshold(lines, G_range): # 實驗組
    _list = []
    for l in lines:
        j = next((i for i, x in enumerate(l) if (x>1e-6)), None)
        _list.append(np.round(G_range[j], 5))
    return _list

def find_threshold_conventional(con_line, G_range): # 對照組
    j = next((i for i, x in enumerate(con_line) if (x>1e-6)), None)
    return np.round(G_range[j], 5)


# In[30]:


th_list_2A = find_threshold(q_lines_2A, G_range2)
th_con_2A = find_threshold_conventional(q_lines_con_2A, G_range2)


# In[31]:


with open(thrs_dir + 'near-far_w=2_' + 'd' + str(d) + '.csv', 'a', newline = '') as csvFile:
    csvWriter = csv.writer(csvFile, delimiter = ',')
    if 'q_lines_con_2A' in locals():
        csvWriter.writerow(['near-far (conventional)', th_con_2A])
    csvWriter.writerow([K, min(th_list_2A), max(th_list_2A)])


# In[32]:


th_list_2A = find_threshold(q_lines_2A3, G_range2)


# In[33]:


with open(thrs_dir + 'near-far_w=3_' +'d' + str(d) + '.csv', 'a', newline = '') as csvFile:
    csvWriter = csv.writer(csvFile, delimiter = ',')
    if 'q_lines_con_2A' in locals():
        csvWriter.writerow(['near-far (conventional)', th_con_2A])
    csvWriter.writerow([K, min(th_list_2A), max(th_list_2A)])


# In[34]:


th_list_2A = find_threshold(q_lines_2A4, G_range2)


# In[35]:


with open(thrs_dir + 'near-far_w=4_' + 'd' + str(d) + '.csv', 'a', newline = '') as csvFile:
    csvWriter = csv.writer(csvFile, delimiter = ',')
    if 'q_lines_con_2A' in locals():
        csvWriter.writerow(['near-far (conventional)', th_con_2A])
    csvWriter.writerow([K, min(th_list_2A), max(th_list_2A)])

