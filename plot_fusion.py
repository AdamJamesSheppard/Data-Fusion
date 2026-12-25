"""Illustrate Gaussian likelihood weighting and a seeded EKF experiment."""
import importlib.util
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from gaussian_fusion import fuse_gaussian_measurements

def main():
    spec=importlib.util.spec_from_file_location("sensor_filter", Path(__file__).with_name("kalman filter with two sensors.py"))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    mu, cov=fuse_gaussian_measurements([[0.],[2.]], [[[1.]],[[9.]]])
    x=np.linspace(-5,7,400)
    def density(mean,var): return np.exp(-(x-mean)**2/(2*var))/np.sqrt(2*np.pi*var)
    report, truth, fused, estimates=m.run_experiment(seed=42,n_steps=100)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    axs[0].plot(x,density(0,1),label="Sensor 1: variance 1")
    axs[0].plot(x,density(2,9),label="Sensor 2: variance 9")
    axs[0].plot(x,density(mu[0],cov[0,0]),label="Fused posterior",linewidth=2.5)
    axs[0].set(xlabel="State",ylabel="Density",title="Gaussian fusion (flat prior)")
    axs[0].legend(fontsize=8)
    t=np.arange(len(truth))*report["dt"]
    axs[1].plot(t,truth[:,0],label="Simulated state")
    axs[1].plot(t,fused[:,0],alpha=.5,label="Fused observation")
    axs[1].plot(t,estimates[:,0],label="EKF estimate")
    axs[1].set(xlabel="Time",ylabel="First Lorenz-96 component",title="Synthetic filtering illustration")
    axs[1].legend(fontsize=8)
    fig.savefig("fusion_example.svg");plt.close(fig)

if __name__=="__main__":main()
