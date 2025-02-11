#!/usr/bin/env python
# coding: utf-8

# # Theoretical numerical validation of convolutional Poisson Receivers - IRSA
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


# ## 1. Parameters of recurrence and plotting

# In[2]:


# d = 6
# K = 40 # number of class of recievers
# ITER_TIMES = 50000*K
G_range = np.arange(0.5,1.0001,0.0001)  # 此處的G相當於LDPC中delta的地位
G_tick = np.arange(0.5,1.1,0.1)


# In[3]:


d = int(sys.argv[1])
K = int(sys.argv[2])
ITER_TIMES = 10000000*K
eps = 1e-10

# In[4]:


plot_dir = "./theoretical/"
plot_dir2 = "./theoretical/conv_IRSA_plot/w=2_d" + str(d) + '/'
plot_dir3 = "./theoretical/conv_IRSA_plot/w=3_d" + str(d) + '/'
plot_dir4 = "./theoretical/conv_IRSA_plot/w=4_d" + str(d) + '/'
plot_conv = "./theoretical/conv_IRSA_plot/conventional/"
data_dir2 = "./theoretical/conv_IRSA_data/w=2_d" + str(d) + '/'
data_dir3 = "./theoretical/conv_IRSA_data/w=3_d" + str(d) + '/'
data_dir4 = "./theoretical/conv_IRSA_data/w=4_d" + str(d) + '/'
data_conv = "./theoretical/conv_IRSA_data/conventional/"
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

# ### (1) Regular convoluted IRSA: exmaple 5 from Prof. Chang's paper

# In[5]:


def P_suc(rho):
    return np.exp(-rho)
    
def lambda_(z):
    return np.power(z,d-1)


# ## 3. Recurence relations 

# ### (1) Convoluted IRSA, window size $w=2$: exmaple 5 from Prof. Chang's paper
# $$q_1^{(i+1)}=\bigg(1-\frac{1}{2}e^{-\frac{1}{2}Gdq_1^{(i)}}-\frac{1}{2}e^{-\frac{1}{2}Gd(q^{(i)}_1+q^{(i)}_2)}\bigg)^{d-1}$$
# $$q_k^{(i+1)}=\bigg(1-\frac{1}{2}e^{-\frac{1}{2}Gd(q_{k-1}^{(i)}+q_{k}^{(i)})}-\frac{1}{2}e^{-\frac{1}{2}Gd(q^{(i)}_k+q^{(i)}_{k+1})}\bigg)^{d-1}$$
# $$q_{K-1}^{(i+1)}=\bigg(1-\frac{1}{2}e^{-\frac{1}{2}Gd(q_{K-2}^{(i)}+q_{K-1}^{(i)})}-\frac{1}{2}e^{-\frac{1}{2}Gdq^{(i)}_{K-1}}\bigg)^{d-1}$$
# 令$q^{(i)}=(q_1^{(i)},...,q_K^{(i)})$

# In[6]:


q_lines = [] # 此處的q_k相當於過去的beta，至於alpha則相當於p_k，但此時我們不計較
iter_K = [] # 迭代次數隨G而變的情形


# In[7]:


for G in tqdm(G_range): # G取值範圍
    q_G_i = [[1] * K] # 對當前這個G值與所有class k而言,q的initial condition為q^{(0)}_k=1
    for i in range(0,ITER_TIMES): # 每一點迭代至多幾次
        q_G_i_k = [] # 逐個class討論
        for k in range(0, K-1): # q共K條線, paper上的下標1代表此處的index k=0
            if (k==0): # 第一個class
                new_q = np.power(1-0.5*np.exp(-0.5*G*d*q_G_i[i][0])-0.5*np.exp(-0.5*G*d*(q_G_i[i][0]+q_G_i[i][1])), 
                                 d-1)
            elif (k==K-2): # 第K-1個class
                new_q = np.power(1 - 0.5*np.exp(-0.5*G*d*(q_G_i[i][K-3]+q_G_i[i][K-2])) -                                  0.5*np.exp(-0.5*G*d*q_G_i[i][K-2]), 
                                 d-1)
            else: # 其他的class
                new_q = np.power(1 - 0.5*np.exp(-0.5*G*d*(q_G_i[i][k-1]+q_G_i[i][k])) -                                  0.5*np.exp(-0.5*G*d*(q_G_i[i][k]+q_G_i[i][k+1])), 
                                 d-1)
            q_G_i_k.append(new_q) # 將所有class加到當前G值迭代的向量裡面     
        
        diff_q = []
        for x,y in zip(q_G_i[-1], q_G_i_k):
            diff_q.append(abs(x-y))
        if (all(d <= eps for d in diff_q)):
            break
            
        q_G_i.append(q_G_i_k)

    iter_K.append(i)
    q_lines.append(q_G_i[-1])


# In[8]:


q_lines = np.array(q_lines).transpose()


# 繪製迭代次數與$G$值的關係圖

# In[9]:


fig = plt.figure(figsize=(6.4,4.8), dpi=200)
plt.xticks(G_tick) # 設定刻度
plt.grid(color = 'blue', linestyle = '-', linewidth = 1) # 設定網格
plt.title('Iteration times (Convoluted IRSA, ' + r'$w=2$' + ')', fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("count") # y軸標題
plt.plot(G_range, iter_K, '--')
x = G_range[iter_K.index(max(iter_K))]
y = max(iter_K)
plt.annotate('(' + str(x)[0:6] + ',' + str(y) + ')', (x,y))
plt.savefig(plot_dir2 + 'iteration_times_IRSA' + '_K=' + str(K) + '_d=' + str(d) +             '_convoluted.png')
#plt.show()


# 儲存紀錄

# In[10]:


l=1
for lines in q_lines:
    dict = {'G': G_range, 'q': lines}
    df = pd.DataFrame(dict)
    df.to_csv(data_dir2 + 'q_K=' + str(K) + '_' + str(l) + '.csv')
    l= l + 1


# ### (2) Convoluted IRSA, window size $w=3$
# $$q_1^{(i+1)}=\bigg(1-\frac{1}{3}e^{-\frac{1}{3}Gdq_1^{(i)}}-\frac{1}{3}e^{-\frac{1}{3}Gd(q^{(i)}_1+q^{(i)}_2)}\bigg)^{d-1}$$
# $$q_k^{(i+1)}=\bigg(1-\frac{1}{2}e^{-\frac{1}{2}Gd(q_{k-1}^{(i)}+q_{k}^{(i)})}-\frac{1}{2}e^{-\frac{1}{2}Gd(q^{(i)}_k+q^{(i)}_{k+1})}\bigg)^{d-1}$$
# $$q_{K-1}^{(i+1)}=\bigg(1-\frac{1}{2}e^{-\frac{1}{2}Gd(q_{K-2}^{(i)}+q_{K-1}^{(i)})}-\frac{1}{2}e^{-\frac{1}{2}Gdq^{(i)}_{K-1}}\bigg)^{d-1}$$
# 令$q^{(i)}=(q_1^{(i)},...,q_K^{(i)})$

# In[15]:


q_lines3 = [] # 此處的q_k相當於過去的beta，至於alpha則相當於p_k，但此時我們不計較
iter_K = [] # 迭代次數隨G而變的情形
for G in tqdm(G_range): # G取值範圍
    q_G_i = [[1] * K] # 對當前這個G值與所有class k而言,q的initial condition為q^{(0)}_k=1
    for i in range(0,ITER_TIMES): # 每一點迭代至多幾次
        q_G_i_k = [] # 逐個class討論
        for k in range(0, K-2): # q共K條線, paper上的下標1代表此處的index k=0
            if (k==0): # 第一個class
                new_q = np.power(1-(1/3)*np.exp(-(1/3)*G*d*q_G_i[i][0])                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][0]+q_G_i[i][1]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2])), 
                                 d-1)
            elif (k==1):
                new_q = np.power(1- (1/3)*np.exp(-(1/3)*(G*d*q_G_i[i][0]+q_G_i[i][1]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3])),
                                 d-1)
            elif (k==K-4):
                new_q = np.power(1 - (1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][K-5]+q_G_i[i][K-4]+q_G_i[i][K-3]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][K-4]+q_G_i[i][K-3])), 
                                 d-1)
            elif (k==K-3): # 第K-1個class
                new_q = np.power(1 - (1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][K-5]+q_G_i[i][K-4]+q_G_i[i][K-3]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][K-4]+q_G_i[i][K-3]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][K-3])), 
                                 d-1)
            else: # 其他的class
                new_q = np.power(1 - (1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][k-2]+q_G_i[i][k-1]+q_G_i[i][k]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][k-1]+q_G_i[i][k]+q_G_i[i][k+1]))                                 -(1/3)*np.exp(-(1/3)*G*d*(q_G_i[i][k]+q_G_i[i][k+1]+q_G_i[i][k+2])), 
                                 d-1)
            q_G_i_k.append(new_q) # 將所有class加到當前G值迭代的向量裡面     
        
        diff_q = []
        for x,y in zip(q_G_i[-1], q_G_i_k):
            diff_q.append(abs(x-y))
        if (all(d <= eps for d in diff_q)):
            break
            
        q_G_i.append(q_G_i_k)

    iter_K.append(i)
    q_lines3.append(q_G_i[-1])
    
q_lines3 = np.array(q_lines3).transpose()


# In[16]:


fig = plt.figure(figsize=(6.4,4.8), dpi=200)
plt.xticks(G_tick) # 設定刻度
plt.grid(color = 'blue', linestyle = '-', linewidth = 1) # 設定網格
plt.title('Iteration times (Convoluted IRSA, ' + r'$w=3$' + ')', fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("count") # y軸標題
plt.plot(G_range, iter_K, '--')
x = G_range[iter_K.index(max(iter_K))]
y = max(iter_K)
plt.annotate('(' + str(x)[0:6] + ',' + str(y) + ')', (x,y))
plt.savefig(plot_dir3 + 'iteration_times_IRSA' + '_K=' + str(K) + '_d=' + str(d) +             '_convoluted.png')
#plt.show()


# In[17]:


l=1
for lines in q_lines3:
    dict = {'G': G_range, 'q': lines}
    df = pd.DataFrame(dict)
    df.to_csv(data_dir3 + 'q_K=' + str(K) + '_' + str(l) + '.csv')
    l= l + 1


# ### (3) Convoluted IRSA, window size $w=4$

# In[18]:


q_lines4 = [] # 此處的q_k相當於過去的beta，至於alpha則相當於p_k，但此時我們不計較
iter_K = [] # 迭代次數隨G而變的情形
for G in tqdm(G_range): # G取值範圍
    q_G_i = [[1] * K] # 對當前這個G值與所有class k而言,q的initial condition為q^{(0)}_k=1
    for i in range(0,ITER_TIMES): # 每一點迭代至多幾次
        q_G_i_k = [] # 逐個class討論
        for k in range(0, K-3): # q共K條線, paper上的下標1代表此處的index k=0
            if (k==0): # 第一個class
                new_q = np.power(1-(1/4)*np.exp(-(1/4)*G*d*q_G_i[i][0])                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3])), 
                                 d-1)
            elif (k==1):
                new_q = np.power(1- (1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3]+q_G_i[i][4])),
                                 d-1)
            elif (k==2):
                new_q = np.power(1- (1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][0]+q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][1]+q_G_i[i][2]+q_G_i[i][3]+q_G_i[i][4]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][2]+q_G_i[i][3]+q_G_i[i][4]+q_G_i[i][5])),
                                 d-1)
            elif (k==K-6):
                new_q = np.power(1- (1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-9]+q_G_i[i][K-8]+q_G_i[i][K-7]+q_G_i[i][K-6]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-8]+q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4])),
                                 d-1)
            elif (k==K-5):
                new_q = np.power(1- (1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-8]+q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-5]+q_G_i[i][K-4])),
                                 d-1)
            elif (k==K-4): # 第K-1個class
                new_q = np.power(1- (1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-7]+q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-6]+q_G_i[i][K-5]+q_G_i[i][K-4]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-5]+q_G_i[i][K-4]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][K-4])),
                                 d-1)
            else: # 其他的class
                new_q = np.power(1 - (1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][k-3]+q_G_i[i][k-2]+q_G_i[i][k-1]+q_G_i[i][k]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][k-2]+q_G_i[i][k-1]+q_G_i[i][k]+q_G_i[i][k+1]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][k-1]+q_G_i[i][k]+q_G_i[i][k+1]+q_G_i[i][k+2]))                                 -(1/4)*np.exp(-(1/4)*G*d*(q_G_i[i][k]+q_G_i[i][k+1]+q_G_i[i][k+2]+q_G_i[i][k+3])), 
                                 d-1)
            q_G_i_k.append(new_q) # 將所有class加到當前G值迭代的向量裡面     
        
        diff_q = []
        for x,y in zip(q_G_i[-1], q_G_i_k):
            diff_q.append(abs(x-y))
        if (all(d <= eps for d in diff_q)):
            break
            
        q_G_i.append(q_G_i_k)

    iter_K.append(i)
    q_lines4.append(q_G_i[-1])
    
q_lines4 = np.array(q_lines4).transpose()


# In[19]:


fig = plt.figure(figsize=(6.4,4.8), dpi=200)
plt.xticks(G_tick) # 設定刻度
plt.grid(color = 'blue', linestyle = '-', linewidth = 1) # 設定網格
plt.title('Iteration times (Convoluted IRSA, ' + r'$w=4$' + ')', fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("count") # y軸標題
plt.plot(G_range, iter_K, '--')
x = G_range[iter_K.index(max(iter_K))]
y = max(iter_K)
plt.annotate('(' + str(x)[0:7] + ',' + str(y) + ')', (x,y))
plt.savefig(plot_dir4 + 'iteration_times_IRSA' + '_K=' + str(K) + '_d=' + str(d) +             '_convoluted.png')
#plt.show()


# In[20]:


l=1
for lines in q_lines4:
    dict = {'G': G_range, 'q': lines}
    df = pd.DataFrame(dict)
    df.to_csv(data_dir4 + 'q_K=' + str(K) + '_' + str(l) + '.csv')
    l= l + 1


# ### (4) 對照組：conventional
# 
# Recall that for the original coded Poisson receivers with one class of users and one class of receivers, we have
# $$q^{(i+1)}=\lambda\big(1-P_\text{suc}(q^{(i)}G\Lambda'(1))\big)$$
# $$q^{(0)}=1$$

# In[17]:


q_lines_con = []
iter_K = []


# In[18]:


if (K==40):
    for G in tqdm(G_range): # G取值範圍
        q_G_con = [1] # initial condition
        for i in range(1,ITER_TIMES): # 每一點迭代1000次     
            new_q = lambda_((1 - P_suc(q_G_con[i-1]*G*d)))
            if (abs(q_G_con[-1] - new_q) <= eps):
                break
            q_G_con.append(new_q)
            
        iter_K.append(i)
        q_lines_con.append(q_G_con[-1])
        
    
    fig = plt.figure(figsize=(6.4, 4.8), dpi=200)
    plt.xticks(G_tick) # 設定刻度
    plt.grid(color = 'blue', linestyle = '-', linewidth = 1) # 設定網格
    plt.title('Iteration times (conventional IRSA)', fontsize = 14) # 標題
    plt.xlabel(r'$G$') # x軸標題
    plt.ylabel("count") # y軸標題
    plt.plot(G_range, iter_K, '--')
    x = G_range[iter_K.index(max(iter_K))]
    y = max(iter_K)
    plt.annotate('(' + str(x)[0:7] + ',' + str(y) + ')', (x,y))
    plt.savefig(plot_conv + 'iteration_times_IRSA' + '_K=' + str(K) + '_d=' + str(d) +                 '_conventional.png')
    #plt.show()


# In[19]:


if (K==40):
    dict = {'G': G_range, 'q': q_lines_con}         
    df = pd.DataFrame(dict)
    df.to_csv(data_conv + 'conventional' + '.csv') 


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
df = pd.read_csv(data_conv + 'conventional' + '.csv', usecols=col_list)
q_lines_con = list(df["q"])


# ### (1) Convoluted IRSA, window size $w=2$

# In[22]:


fig = plt.figure(figsize=(8,6), dpi=200)

plt.xticks(G_tick) # 設定刻度
plt.grid(color = 'blue', linestyle = '--', linewidth = 1) # 設定網格
plt.title('Convoluted IRSA, ' + r'$w=2$' + '\n' +           r'$\lim_{i\to\infty}q_k^{(i)}$' + ' (theoretical, ' + r', d=' + 
          str(d) + r', $K=$' + str(K) + ')', 
          fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("probability.") # y軸標題

colormap = plt.cm.gist_ncar # 顏色輪流出現
    
lines = []
    
conventional_line = plt.plot(G_range, q_lines_con, '--')
for l in q_range:
    line = plt.plot(G_range, q_lines[l], '-')
    lines.append(r'$k=$' + str(l+1))
lines.insert(0, 'conventional IRSA')
plt.legend(lines)
    
plt.savefig(plot_dir2 + 'q_K=' + str(K) + '_d=' + str(d) + '_theoretical.png')
#plt.show()


# ### (2) Convoluted IRSA, window size $w=3$

# In[23]:


fig = plt.figure(figsize=(8,6), dpi=200)

plt.xticks(G_tick) # 設定刻度
plt.grid(color = 'blue', linestyle = '--', linewidth = 1) # 設定網格
plt.title('Convoluted IRSA, ' + r'$w=3$' + '\n' +           r'$\lim_{i\to\infty}q_k^{(i)}$' + ' (theoretical, ' + r', d=' + 
          str(d) + r', $K=$' + str(K) + ')', 
          fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("probability.") # y軸標題

colormap = plt.cm.gist_ncar # 顏色輪流出現
    
lines = []
    
conventional_line = plt.plot(G_range, q_lines_con, '--')
for l in q_range:
    line = plt.plot(G_range, q_lines3[l], '-')
    lines.append(r'$k=$' + str(l+1))
lines.insert(0, 'conventional IRSA')
plt.legend(lines)
    
plt.savefig(plot_dir3 + 'q_K=' + str(K) + '_d=' + str(d) + '_theoretical.png')
#plt.show()


# ### (3) Convoluted IRSA, window size $w=4$

# In[24]:


fig = plt.figure(figsize=(8,6), dpi=200)

plt.xticks(G_tick) # 設定刻度
plt.grid(color = 'blue', linestyle = '--', linewidth = 1) # 設定網格
plt.title('Convoluted IRSA, ' + r'$w=4$' + '\n' +           r'$\lim_{i\to\infty}q_k^{(i)}$' + ' (theoretical, ' + r', d=' + 
          str(d) + r', $K=$' + str(K) + ')', 
          fontsize = 14) # 標題
plt.xlabel(r'$G$') # x軸標題
plt.ylabel("probability.") # y軸標題

colormap = plt.cm.gist_ncar # 顏色輪流出現
    
lines = []
    
conventional_line = plt.plot(G_range, q_lines_con, '--')
for l in q_range:
    line = plt.plot(G_range, q_lines4[l], '-')
    lines.append(r'$k=$' + str(l+1))
lines.insert(0, 'conventional IRSA')
plt.legend(lines)
    
plt.savefig(plot_dir4 + 'q_K=' + str(K) + '_d=' + str(d) + '_theoretical.png')
#plt.show()


# ## 5. Percolation Threshold

# In[25]:


def find_threshold(lines): # 實驗組
    _list = []
    for l in lines:
        j = next((i for i, x in enumerate(l) if (x>1e-6)), None)
        _list.append(np.round(G_range[j], 5))
    return _list

def find_threshold_conventional(con_line): # 對照組
    j = next((i for i, x in enumerate(con_line) if (x>1e-6)), None)
    return np.round(G_range[j], 5)


# In[32]:


th_list = find_threshold(q_lines)
th_con = find_threshold_conventional(q_lines_con)


# In[33]:


with open(thrs_dir + 'convIRSA_w=2_' + 'd' + str(d) + '.csv', 'a', newline = '') as csvFile:
    csvWriter = csv.writer(csvFile, delimiter = ',')
    if 'q_lines_con' in locals():
        csvWriter.writerow(['IRSA (conventional)', th_con])
    csvWriter.writerow([K, min(th_list), max(th_list)])


# In[34]:


th_list3 = find_threshold(q_lines3)


# In[35]:


with open(thrs_dir + 'convIRSA_w=3_' + 'd' + str(d) + '.csv', 'a', newline = '') as csvFile:
    csvWriter = csv.writer(csvFile, delimiter = ',')
    if 'q_lines_con' in locals():
        csvWriter.writerow(['IRSA (conventional)', th_con])
    csvWriter.writerow([K, min(th_list3), max(th_list3)])


# In[36]:


th_list4 = find_threshold(q_lines4)


# In[37]:


with open(thrs_dir + 'convIRSA_w=4_' + 'd' + str(d) + '.csv', 'a', newline = '') as csvFile:
    csvWriter = csv.writer(csvFile, delimiter = ',')
    if 'q_lines_con' in locals():
        csvWriter.writerow(['IRSA (conventional)', th_con])
    csvWriter.writerow([K, min(th_list4), max(th_list4)])

