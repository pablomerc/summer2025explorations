import numpy as np
import matplotlib.pyplot as plt
import time
import libpysal, esda
from libpysal.weights import DistanceBand


from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.feature_selection import mutual_info_regression

from pyclustering.utils import distance_metric, type_metric
# from pyclustering.utils.stat import hopkins
from pyclustertend import hopkins

import numpy as np




def generate_dataset(dim=2,N=4,verbose=False,scale=10,noise_sigma=0):

    dataset1=[]
    for i in range(dim):
        # X=np.random.rand(N)*scale
        X=np.random.normal(0,1,N)
        dataset1.append(X)
    Y=np.random.rand(N)
    dataset1.append(Y)
    dataset1=np.array(dataset1)

    dataset2=[]
    for i in range(dim):
        # X=np.random.rand(N)
        X=np.random.normal(0,.1,N)
        dataset2.append(X)

    # start with an array of ones
    Y2 = np.ones_like(dataset2[0])    # shape (N,)
    for i, X in enumerate(dataset2):
        # e.g. first iteration i=0: cos(4*X1 + 0)
        #      second    i=1: cos(4*X2 + π/2)
        Y2 *= np.cos(4 * X + i * np.pi/2)
    mean_Y2=np.mean(Y2)
    std_Y2=np.std(Y2)
    # Y2+=np.random.normal(mean_Y2,noise_sigma,N)
    Y2+=np.random.normal(0,noise_sigma*std_Y2,N)
    dataset2.append(Y2)   # now dataset2 has [X1, X2, Y2]
    dataset2=np.array(dataset2)


    if verbose==True:
        print("dataset 1:",dataset1)
        print("First row (X1):",dataset1[0])
        print("dataset 2:",dataset2)
        print("First row (X1):",dataset2[0])
        print("First row (X2):",dataset2[1])
        print("First row (Y):",Y2)

    return dataset1, dataset2


def measure_structure_r2(dataset1,dataset2):
    # X is shape (n_samples,2), y is (n_samples,)
    R2_list=[]
    for dataset in [dataset1,dataset2]:
        X=dataset[:-1].T
        y=dataset[-1]
        model = RandomForestRegressor()
        scores = cross_val_score(model, X, y, cv=5, scoring='r2')
        R2_list.append(np.mean(scores))
    return R2_list

def measure_mi(dataset1,dataset2,verbose=False):
    # returns MI(X_i; Y) for each feature - uses k-NN under the hood
    mi_sum_list=[]
    mi_list=[]
    for dataset in [dataset1,dataset2]:
        X=dataset[:-1].T
        y=dataset[-1]
        mi=mutual_info_regression(X,y,n_neighbors=10)
        if verbose:
            print("MI for X1:", mi[0], " MI for X2:", mi[1])
            print("Total MI ≈", mi.sum())
        mi_list.append(mi)
        mi_sum_list.append(mi.sum())
    return mi_sum_list,mi_list

def measure_spatial_autocorr(d1,d2,verbose=False):

    moran_i_list=[]
    for dataset in [d1,d2]:
        X=dataset[:-1].T
        y=dataset[-1]
        # build a spatial weights matrix (e.g. neighbors within radius)
        w = DistanceBand.from_array(X, threshold=0.1, binary=True, silence_warnings=True)

        moran = esda.Moran(y, w)
        if verbose:
            print("Moran’s I:", moran.I, " p-value:", moran.p_norm)
        moran_i_list.append(moran.I)

    return moran_i_list


def measure_hopkins_stat(d1,d2,verbose=False):
    h_list=[]
    for dataset in [d1,d2]:
        X=dataset[:].T
        h=hopkins(X,150)
        if verbose:
            print("Hopkins-statistic:", h)
        h_list.append(h)
    return h_list

def plot_dataset(d1, d2, sigma):
    # compute metrics
    r2_list = measure_structure_r2(d1, d2)
    mi_sum_list, mi_list = measure_mi(d1, d2)
    moran_i_list=measure_spatial_autocorr(d1,d2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for idx, (data, ax) in enumerate(zip((d1, d2), axes)):
        sc = ax.scatter(data[0], data[1], c=data[2], s=20, cmap='viridis')
        ax.set_xlabel('X1')
        ax.set_ylabel('X2')
        ax.set_title(f"Dataset {idx+1}")
        plt.colorbar(sc, ax=ax, label='Y')

        # Add text box with R2 and MI
        textstr = (
            f"R² = {r2_list[idx]:.2f}\n"
            f"MI(X₁;Y) = {mi_list[idx][0]:.2f}\n"
            f"MI(X₂;Y) = {mi_list[idx][1]:.2f}\n"
            f"Σ MI = {mi_sum_list[idx]:.2f}\n"
            f"Moran's I: {moran_i_list[idx]:.2f}"
        )
        if idx==1:
            textstr=f"Sigma: {sigma:.2f}\n" + textstr

        # Add text box at the bottom
        ax.text(
        0.05, 0.05, textstr,
        ha='left', va='bottom',
        fontsize=11,
        bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'),
        transform=ax.transAxes
        )


    plt.tight_layout()
    plt.show()


def study_statistics(dim=2,N=1000,sigma_list=[0,0.5,1]):

    r2_d1_list=[]
    r2_d2_list=[]

    mi_sum_d1_list=[]
    mi_sum_d2_list=[]

    moran_i_d1_list=[]
    moran_i_d2_list=[]

    for noise_sigma in sigma_list:
        d1,d2=generate_dataset(dim=dim,N=N,verbose=False,scale=1,noise_sigma=noise_sigma)
        r2_list = measure_structure_r2(d1, d2)
        mi_sum_list, mi_list = measure_mi(d1, d2)
        # moran_i_list=measure_spatial_autocorr(d1,d2)

        r2_d1_list.append(r2_list[0])
        r2_d2_list.append(r2_list[1])
        mi_sum_d1_list.append(mi_sum_list[0])
        mi_sum_d2_list.append(mi_sum_list[1])
        # moran_i_d1_list.append(moran_i_list[0])
        # moran_i_d2_list.append(moran_i_list[1])

    #Plot the results
    # plt.plot(sigma_list,r2_d1_list,label="R2_d1")
    plt.plot(sigma_list,r2_d2_list,label="R2")
    # plt.plot(sigma_list,mi_sum_d1_list,label="MI_sum_d1")
    plt.plot(sigma_list,mi_sum_d2_list,label="MI_sum")
    # plt.plot(sigma_list,moran_i_d1_list,label="Moran_i_d1")
    # plt.plot(sigma_list,moran_i_d2_list,label="Moran_i")

    plt.grid(True)

    plt.xlabel("Noise Sigma")
    plt.ylabel("Value")
    plt.title("Structure Measurement"+" N="+str(N)+" dim="+str(dim))
    plt.legend()


    plt.show()

    return r2_d1_list,r2_d2_list,mi_sum_d1_list,mi_sum_d2_list,sigma_list


def calculate_runtime(dim=2,N=1000,sigma=0):
    d1, d2 = generate_dataset(dim=dim, N=N, verbose=False, scale=10, noise_sigma=sigma)

    start_time=time.time()
    r2_list = measure_structure_r2(d1, d2)
    end_time=time.time()
    time_r2=end_time-start_time

    start_time=time.time()
    mi_sum_list, mi_list = measure_mi(d1, d2)
    end_time=time.time()
    time_mi=end_time-start_time

    start_time=time.time()
    moran_i_list=measure_spatial_autocorr(d1,d2)
    end_time=time.time()
    time_moran=end_time-start_time

    return time_r2,time_mi,time_moran



if __name__ == '__main__':
    # generate_and_plot()
    # noise_sigma=0
    # dataset1,dataset2=generate_dataset(dim=2,N=300,verbose=False,scale=5,noise_sigma=noise_sigma)
    # plot_dataset(dataset1,dataset2,sigma=noise_sigma)

    # measure_mi(dataset1,dataset2)
    # measure_spatial_autocorr(dataset1,dataset2)
    # measure_hopkins_stat(dataset1,dataset2,verbose=True)


    ### Generating the plot for the different structure measurement methods
    sigma_list = np.linspace(0,1,5)
    sigma_list=list(sigma_list)
    study_statistics(dim=20,N=10_000,sigma_list=sigma_list)


    # Calculate the runtimes
    # N=128
    # dim=20
    # sigma=0.5

    # time_r2,time_mi,time_moran=calculate_runtime(dim=dim,N=N,sigma=sigma)
    # print(f"N: {N}, dim: {dim}, sigma: {sigma}")
    # print(f"Runtime for R2: {time_r2} seconds")
    # print(f"Runtime for MI: {time_mi} seconds")
    # print(f"Runtime for Moran's I: {time_moran} seconds")
