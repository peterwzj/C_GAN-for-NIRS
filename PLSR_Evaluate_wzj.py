###说明：一个评价函数，用于评价各种预处理方法的效果（使用PLSR+R+RMSE进行评价）
###根据R和RMSE计算公式编写计算函数：
import numpy as np
def Cal_6(y_true,y_pred):#返回6个返回值（适用回归检测模型）
    if y_true.shape == y_pred.shape:
        a = y_true.shape[0]*np.sum(y_true*y_pred)
        b = np.sum(y_true)
        c = np.sum(y_pred)
        d = y_true.shape[0]*np.sum(y_true**2)
        e = (np.sum(y_true))**2
        f = y_true.shape[0]*np.sum(y_pred**2)
        g = (np.sum(y_pred))**2
        #相关系数
        R = (a-b*c)/np.sqrt((d-e)*(f-g))
        
        h = np.sum((y_true-y_pred)**2)
        RMSE = np.sqrt(h/y_true.shape[0])
        
        R2 = R**2
        MSE = (h/y_true.shape[0])
        
        MAE = np.mean(np.abs(y_true-y_pred))
        MRE = np.mean(np.abs((y_true-y_pred)/y_true))
    else:
        raise ValueError
    return R,RMSE,R2,MSE,MAE,MRE

def Cal_R_RMSE(y_true,y_pred):
    if y_true.shape == y_pred.shape:
        a = y_true.shape[0]*np.sum(y_true*y_pred)
        b = np.sum(y_true)
        c = np.sum(y_pred)
        d = y_true.shape[0]*np.sum(y_true**2)
        e = (np.sum(y_true))**2
        f = y_true.shape[0]*np.sum(y_pred**2)
        g = (np.sum(y_pred))**2
        #相关系数
        R = (a-b*c)/np.sqrt((d-e)*(f-g))
        
        h = np.sum((y_true-y_pred)**2)
        RMSE = np.sqrt(h/y_true.shape[0])
        
    else:
        raise ValueError
    return R,RMSE

#第二个函数计算相关系数和均方根误差：
def Cal_R_RMSE_1(y_true,y_pred):
    y_true = y_true.squeeze()
    y_pred = y_pred.squeeze()
    if y_true.shape[0] == y_pred.shape[0]:
        y_true_avg = np.mean(y_true)
        y_pred_avg = np.mean(y_pred)
        a = np.sum((y_true-y_true_avg)*(y_pred-y_pred_avg))
        b = np.sqrt(np.sum((y_true-y_true_avg)**2))
        c = np.sqrt(np.sum((y_pred-y_pred_avg)**2))
        R = a/(b*c)
        RMSE = np.sqrt(np.sum((y_pred-y_true)**2)/y_true.shape[0])
    else:
        raise ValueError
    return R,RMSE

##计算决定系数：
def Cal_R2(y_true,y_pred):
    #y_true为模型观测值（真值）,为np.array类型
    #y_pred为模型预测值,为np.array类型
    #第一步：先计算总平方和SST：
    y_true_mean = np.mean(y_true)
    SST = np.sum(np.power(y_true-y_true_mean,2))
    #第二步：再计算残差平方和SSR：
    SSR = np.sum(np.power(y_true-y_pred,2))
    R2 = 1-(SSR/SST)
    return R2 #决定系数

#法2计算决定系数：
from sklearn.metrics import r2_score
def Cal_R2_1(y_true,y_pred):
    return r2_score(y_true,y_pred)

#SPXY划分训练集和测试集：
def spxy(x, y, test_size=0.2):
    """
    :param x: shape (n_samples, n_features)
    :param y: shape (n_sample, )
    :param test_size: the ratio of test_size
    :return: spec_train :(n_samples, n_features)
             spec_test: (n_samples, n_features)
             target_train: (n_sample, )
             target_test: (n_sample, )
    """
    x_backup = x
    y_backup = y   
    M = x.shape[0]            
    N = round((1-test_size) * M)
    samples = np.arange(M)    
 
    y = (y - np.mean(y))/np.std(y)
    D = np.zeros((M, M))
    Dy = np.zeros((M, M))
 
    for i in range(M-1):
        xa = x[i, :]
        ya = y[i]
        for j in range((i+1), M):
            xb = x[j, :]
            yb = y[j]
            D[i, j] = np.linalg.norm(xa-xb)   
            Dy[i, j] = np.linalg.norm(ya - yb) 
 
    Dmax = np.max(D)       
    Dymax = np.max(Dy)
    D = D/Dmax + Dy/Dymax 
 
    maxD = D.max(axis=0)              
    index_row = D.argmax(axis=0)     
    index_column = maxD.argmax()      
 
    m = np.zeros(N)
    m[0] = index_row[index_column]
    m[1] = index_column
    m = m.astype(int)        
 
    dminmax = np.zeros(N)
    dminmax[1] = D[m[0], m[1]]  
 
    for i in range(2, N): 
        pool = np.delete(samples, m[:i])
        dmin = np.zeros(M-i)  
        for j in range(M-i): 
            indexa = pool[j] 
            d = np.zeros(i)  
            for k in range(i):  
                indexb = m[k] 
                if indexa < indexb:  
                    d[k] = D[indexa, indexb]
                else:
                    d[k] = D[indexb, indexa]
            dmin[j] = np.min(d)    
        dminmax[i] = np.max(dmin)   
        index = np.argmax(dmin)    
        m[i] = pool[index]        
 
    m_complement = np.delete(np.arange(x.shape[0]), m)     
 
    spec_train = x[m, :]
    target_train = y_backup[m]
    spec_test = x[m_complement, :]
    target_test = y_backup[m_complement]
 
    return spec_train, spec_test, target_train, target_test

#将上述SVR多折交叉验证功能写成一个函数：
def cross_val_svr(x,y,c=100,g=0.1,n=3):
    from sklearn.svm import SVR
    #输入参数x为预处理及降维后的光谱数据（n_samples,n_features）
    #y为标准化的标签数据：（n_samples,）
    #n为多少折交叉验证，这里默认为3
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n,shuffle=True,random_state=42)#n_split=n折交叉验证
    Rs = []
    R2s = []
    RMSEPs = []
    if x.shape[0] == y.shape[0]:
        for fold_n,(train_index,test_index) in enumerate(kf.split(x)):
            x_train,x_test = x[train_index],x[test_index]
            y_train,y_test = y[train_index],y[test_index]
            #print(y_train.shape,y_test.shape)
            #构建模型并训练
            svr = SVR(kernel='rbf',C=c,gamma=g,epsilon=0.1)
            svr.fit(x_train,y_train)
            y_pred = svr.predict(x_test)
            R,RMSE = Cal_R_RMSE_1(y_test,y_pred)#测试集相关系数，均方根误差
            R2 = r2_score(y_test,y_pred)#决定系数
            RMSEPs.append(RMSE)
            Rs.append(R)
            R2s.append(R2)
            #print('fold %d: 测试集R=%.4f, R2=%.4f,RMSEP = %.4f'%(fold_n,R,R2,RMSE))
        print('Average RMSEP=%.5f'%(np.mean(RMSEPs)))
        return Rs,R2s,RMSEPs 
    else:                  
        raise ValueError
        
#自己编程实现网格搜索SVR最优参数C，g,写成一个函数：
def search_best_svr(x,y):#x,y是已经预处理，降维后的光谱和标准化的标签值
    from sklearn.svm import SVR
    RMSE_best,c_best,g_best = 2,0,0
    for c in np.arange(10,500,10):
        for g in np.arange(0.05,1,0.05):
            x_train,x_test,y_train,y_test = spxy(x,y,test_size=0.3)
            #构建模型并训练
            svr = SVR(kernel='rbf',C=c,gamma=g,epsilon=0.1)
            svr.fit(x_train,y_train)
            y_pred = svr.predict(x_test)
            R,RMSE = Cal_R_RMSE_1(y_test,y_pred)#测试集相关系数，均方根误差
            if RMSE_best>RMSE:#根据测试集预测均方根最小原则挑选best
                RMSE_best = RMSE
                g_best = g
                c_best = c
    print('RMSEP_best: %.4f,c_best: %.4f,g_best: %.4f'%(RMSE_best,c_best,g_best))
    return RMSE_best,c_best,g_best

#获得最优模型，用于测试集，并保存模型
def SVR_save(x,y,c_best,g_best,i):
    from sklearn.svm import SVR
    import pickle,os
    x_train,x_test,y_train,y_test = spxy(x,y,test_size=0.3)
    #构建模型并训练
    svr = SVR(kernel='rbf',C=c_best,gamma=g_best,epsilon=0.1)
    svr.fit(x_train,y_train)
    y_pred = svr.predict(x_test)
    R,RMSE = Cal_R_RMSE_1(y_test,y_pred)
    R2 = r2_score(y_test,y_pred)
    print('SVR模型预测测试集Rp: %.4f,R2: %.4f,RMSEP: %.4f'%(R,R2,RMSE))
    path = r'C:\Users\Think\Documents\34 对自己买的USB2000+采集的数据进行处理txt'
    # 使用 pickle 保存模型
    with open(os.path.join(path,'SVR_best_'+str(i*10)+'.pkl'), 'wb') as file:
        pickle.dump(svr, file)
        
#写一个评价函数，用于评价各种预处理方法的效果（使用PLSR+R+RMSE进行评价）
from sklearn.cross_decomposition import PLSRegression #偏最小二乘回归分析
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler,StandardScaler
import matplotlib.pyplot as plt
from scipy.optimize import leastsq #引入最小二乘算法
#不使用model = LinearRegression()
#和model.fit(x_train,y_train)
#需要拟合的函数func：指定函数的形状

def func(p,x):#p:tuble,可以分解两个值分别给k和b
    k,b=p
    return k*x+b
##偏差函数：x,y都是列表:这里的x,y与上面的xi,yi中是一一对应的
def error(p,x,y):#p:tuble,可以分解两个值分别给k和b
    return func(p,x)-y
#k,b的初始值，可以任意设定,经过几次试验，发现p0的值会影响cost的值：Para[1]
p0=[1,20]

def Eval(data,label):#输入参数data:光谱数据；label：数据标签(如前面的som，erg)
    x_s = StandardScaler().fit_transform(data)
    y_s = StandardScaler().fit_transform(label.reshape(-1,1)) #标准化
    [x_train,x_test,y_train,y_test] = train_test_split(x_s,y_s,
                                                  test_size=0.245,
                                                  random_state=0)#划分为训练集和测试集
    model_pls = PLSRegression(n_components=10)#保留10个主成分
    model_pls.fit(x_train,y_train)
    
    y_train_pred = model_pls.predict(x_train)
    y_test_pred = model_pls.predict(x_test)
    
    Rc,RMSEC = Cal_R_RMSE(y_train.squeeze(),y_train_pred.squeeze())
    Rp,RMSEP = Cal_R_RMSE(y_test.squeeze(),y_test_pred.squeeze())
    
    #画图
    #把error函数中除了p0以外的参数打包到args中(使用要求)
    para = leastsq(error,p0,args=(y_train.squeeze(),y_train_pred.squeeze()))
    #读取结果
    k,b=para[0]
    x = np.arange(np.min(y_train),np.max(y_train),0.001)
    y = k*x+b
    
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    plt.figure()
    plt.subplot(211)
    plt.scatter(y_train.squeeze(),y_train_pred.squeeze(),label='原始光谱数据')
    
    plt.plot(x,y,'k-',label='偏最小二乘回归曲线')
    plt.ylabel('校正训练集预测值')
    plt.title('校正集/测试集真实值及预测值（偏最小二乘回归）')
    plt.legend()
    
    plt.subplot(212)
    plt.scatter(y_test.squeeze(),y_test_pred.squeeze(),label='原始光谱数据')
    x1 = np.arange(np.min(y_test),np.max(y_test),0.001)
    y1 = k*x1+b
    plt.plot(x1,y1,'k-',label='偏最小二乘回归曲线')
    plt.xlabel('测试集真实值')
    plt.ylabel("测试集预测值")
    plt.legend()
    plt.show()
    
    return Rc,RMSEC,Rp,RMSEP

def Eval1(data,label):#输入参数data:光谱数据；label：数据标签(如前面的som，erg)
    x_s = StandardScaler().fit_transform(data)
    y_s = StandardScaler().fit_transform(label.reshape(-1,1)) #标准化
    [x_train,x_test,y_train,y_test] = train_test_split(x_s,y_s,
                                                  test_size=0.245,
                                                  random_state=0)#划分为训练集和测试集
    model_pls = PLSRegression(n_components=10)#保留10个主成分
    model_pls.fit(x_train,y_train)
    
    y_train_pred = model_pls.predict(x_train)
    y_test_pred = model_pls.predict(x_test)
    
    Rc,RMSEC = Cal_R_RMSE(y_train.squeeze(),y_train_pred.squeeze())
    Rp,RMSEP = Cal_R_RMSE(y_test.squeeze(),y_test_pred.squeeze())
    
    #画图
    from sklearn.linear_model import LinearRegression
    model1 = LinearRegression()
    model1.fit(y_train,y_train_pred)
    #读取结果
    k = model1.coef_[0][0]
    b = model1.intercept_[0]
    
    x = np.arange(np.min(y_train),np.max(y_train),0.001)
    y = k*x+b
    
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    plt.figure()
    plt.subplot(211)
    plt.scatter(y_train.squeeze(),y_train_pred.squeeze(),label='原始光谱数据')
    
    plt.plot(x,y,'k-',label='偏最小二乘回归曲线')
    plt.ylabel('校正训练集预测值')
    plt.title('校正集/测试集真实值及预测值（偏最小二乘回归）')
    plt.legend()
    
    plt.subplot(212)
    plt.scatter(y_test.squeeze(),y_test_pred.squeeze(),label='原始光谱数据')
    x1 = np.arange(np.min(y_test),np.max(y_test),0.001)
    y1 = k*x1+b
    plt.plot(x1,y1,'k-',label='偏最小二乘回归曲线')
    plt.xlabel('测试集真实值')
    plt.ylabel("测试集预测值")
    plt.legend()
    plt.show()
    
    return Rc,RMSEC,Rp,RMSEP
