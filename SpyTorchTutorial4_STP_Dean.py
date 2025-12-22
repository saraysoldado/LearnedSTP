# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 18:26:06 2025

@author: ssaray
"""

import os

import h5py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
import scipy.io
import time

import torch
import torch.nn as nn
from utils import get_shd_dataset

experiments = 5
# The coarse network structure and the time steps are dicated by the SHD dataset. 
nb_inputs  = 700
nb_hidden  = 50 # 200 vs 50
nb_outputs = 20

max_time = 1.4

# time_step = 1e-3
dt = 3.5e-3
nb_steps = 400 #400
nb_epochs = 100 

tau_mem = 10e-3*3.5
tau_syn = 5e-3*3.5

alpha   = float(np.exp(-dt/tau_syn))
beta    = float(np.exp(-dt/tau_mem))

seed0    = 20 #20

batch_size = 8 #32

tau_clip = [0.05, 1.0]
U_clip = [0.05, 0.95]


dtype = torch.float

# Check whether a GPU is available
if torch.cuda.is_available():
    device = torch.device("cuda")     
else:
    device = torch.device("cpu")

# # Here we load the Dataset

cache_dir = os.path.expanduser("~/data")
cache_subdir = "hdspikes"
get_shd_dataset(cache_dir, cache_subdir)

train_file = h5py.File(os.path.join(cache_dir, cache_subdir, 'shd_train.h5'), 'r')
test_file = h5py.File(os.path.join(cache_dir, cache_subdir, 'shd_test.h5'), 'r')

# train_file = h5py.File('data/shd_train.h5', 'r')
# test_file = h5py.File('data/shd_test.h5', 'r')

x_train = train_file['spikes']
y_train = train_file['labels']
x_test = test_file['spikes']
y_test = test_file['labels']    


def sparse_data_generator_from_hdf5_spikes(X, y, batch_size, nb_steps, nb_units, max_time, shuffle=True):
    """ This generator takes a spike dataset and generates spiking network input as sparse tensors. 

    Args:
        X: The data ( sample x event x 2 ) the last dim holds (time,neuron) tuples
        y: The labels
    """

    labels_ = np.array(y,dtype=int)
    number_of_batches = len(labels_)//batch_size
    sample_index = np.arange(len(labels_))

    # compute discrete firing times
    firing_times = X['times']
    units_fired = X['units']
    
    time_bins = np.linspace(0, max_time, num=nb_steps)

    if shuffle:
        np.random.shuffle(sample_index)

    total_batch_count = 0
    counter = 0
    
    while counter<number_of_batches:
        batch_index = sample_index[batch_size*counter:batch_size*(counter+1)]

        coo = [ [] for i in range(3) ]
        for bc,idx in enumerate(batch_index):
            times = np.digitize(firing_times[idx], time_bins)
            units = units_fired[idx]
            batch = [bc for _ in range(len(times))]
            
            coo[0].extend(batch)
            coo[1].extend(times)
            coo[2].extend(units)

        i = torch.LongTensor(coo).to(device)
        v = torch.FloatTensor(np.ones(len(coo[0]))).to(device)
    
        #X_batch = torch.sparse.FloatTensor(i, v, torch.Size([batch_size,nb_steps,nb_units])).to(device)
        X_batch = torch.sparse_coo_tensor(i, v, torch.Size([batch_size,nb_steps,nb_units])).to(device)
        y_batch = torch.tensor(labels_[batch_index],device=device)

        yield X_batch.to(device=device), y_batch.to(device=device)

        counter += 1
        

def plot_voltage_traces(mem, spk=None, dim=(3,5), spike_height=5):
    gs=GridSpec(*dim)
    if spk is not None:
        dat = 1.0*mem
        dat[spk>0.0] = spike_height
        dat = dat.detach().cpu().numpy()
    else:
        dat = mem.detach().cpu().numpy()
    for i in range(np.prod(dim)):
        if i==0: a0=ax=plt.subplot(gs[i])
        else: ax=plt.subplot(gs[i],sharey=a0)
        ax.plot(dat[i])
        ax.axis("off")

from IPython.display import clear_output

def live_plot(loss):
    if len(loss) == 1:
        return
    clear_output(wait=True)
    ax = plt.figure(figsize=(3,2), dpi=150).gca()
    ax.plot(range(1, len(loss) + 1), loss)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.xaxis.get_major_locator().set_params(integer=True)
    sns.despine()
    plt.show()

class SurrGradSpike(torch.autograd.Function):
    """
    Here we implement our spiking nonlinearity which also implements 
    the surrogate gradient. By subclassing torch.autograd.Function, 
    we will be able to use all of PyTorch's autograd functionality.
    Here we use the normalized negative part of a fast sigmoid 
    as this was done in Zenke & Ganguli (2018).
    """
    
    scale = 100.0 # controls steepness of surrogate gradient

    @staticmethod
    def forward(ctx, input):
        """
        In the forward pass we compute a step function of the input Tensor
        and return it. ctx is a context object that we use to stash information which 
        we need to later backpropagate our error signals. To achieve this we use the 
        ctx.save_for_backward method.
        """
        ctx.save_for_backward(input)
        out = torch.zeros_like(input)
        out[input > 0] = 1.0
        return out

    @staticmethod
    def backward(ctx, grad_output):
        """
        In the backward pass we receive a Tensor we need to compute the 
        surrogate gradient of the loss with respect to the input. 
        Here we use the normalized negative part of a fast sigmoid 
        as this was done in Zenke & Ganguli (2018).
        """
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad = grad_input/(SurrGradSpike.scale*torch.abs(input)+1.0)**2
        return grad
    
# here we overwrite our naive spike function by the "SurrGradSpike" nonlinearity which implements a surrogate gradient
spike_fn  = SurrGradSpike.apply

# run_snn is also changed now in order to include the recurrent input in the hidden layer computation.

def run_snn(inputs):
    syn = torch.zeros((batch_size,nb_hidden), device=device, dtype=dtype)
    mem = torch.zeros((batch_size,nb_hidden), device=device, dtype=dtype)


    #STP variables, over the x (depression) and u (faciliation) in the Tsodyks papers
    syn_d1 = torch.ones((batch_size, nb_inputs, nb_hidden), dtype=dtype, device =device)
    syn_f1 = U1*torch.ones((batch_size, nb_inputs, nb_hidden), dtype=dtype ,device = device)
    #syn_f1 = torch.ones((batch_size, nb_inputs, nb_hidden), dtype=dtype ,device = device) #uncomment when no stp

    syn_d2 = torch.ones((batch_size, nb_hidden, nb_outputs), dtype=dtype, device =device)
    syn_f2 = U2*torch.ones((batch_size, nb_hidden, nb_outputs), dtype=dtype ,device = device)
    #syn_f2 = torch.ones((batch_size, nb_hidden, nb_outputs), dtype=dtype ,device = device) #uncomment when no stp


    mem_rec = []
    spk_rec = []

    # Compute hidden layer activity
    out = torch.zeros((batch_size, nb_hidden), device=device, dtype=dtype)
    # h1_from_input = torch.einsum("abc,cd->abd", (inputs, w1))
    for t in range(nb_steps):
        # h1 = h1_from_input[:,t] + torch.einsum("ab,bc->ac", (out, v1))
        h1 = torch.einsum("ab,abc->ac", (inputs[:,t,:], w1*syn_d1*syn_f1))
        # h1 = h1_from_input[:,t]
        mthr = mem-1.0
        out = spike_fn(mthr)
        rst = out.detach() # We do not want to backprop through the reset

        new_syn = alpha*syn + h1
        new_mem =(beta*mem +syn)*(1.0-rst)

        new_syn_d1 = syn_d1 + (1 - syn_d1)*dt/tau_d1 - syn_f1 * syn_d1 * inputs[:,t,:].unsqueeze(2) #comment if no stp
        new_syn_f1 = syn_f1 + (U1 - syn_f1)*dt/tau_f1 + U1 *(1 - syn_f1) * inputs[:,t,:].unsqueeze(2) #comment if no stp      
        
        syn_d1 = new_syn_d1 #comment if no stp
        syn_f1 = new_syn_f1 #comment if no stp

        mem_rec.append(mem)
        spk_rec.append(out)
        
        mem = new_mem
        syn = new_syn

    mem_rec = torch.stack(mem_rec,dim=1)
    spk_rec = torch.stack(spk_rec,dim=1)

    # Readout layer
    # h2= torch.einsum("abc,cd->abd", (spk_rec, w2)) #a=batch,b=time,c=hidded,d=out -> batch,time,out
    flt = torch.zeros((batch_size,nb_outputs), device=device, dtype=dtype)
    out = torch.zeros((batch_size,nb_outputs), device=device, dtype=dtype)
    out_rec = [out]
    
    for t in range(nb_steps):
        new_flt = alpha*flt + torch.einsum('ab,abc->ac',spk_rec[:,t,:],w2*syn_d2*syn_f2)
        # new_flt = alpha*flt + torch.einsum('ab,bc->ac',spk_rec[:,t,:],w2)
        # new_flt = alpha*flt + h2[:,t]
        new_out = beta*out +flt

        new_syn_d2 = syn_d2 + (1 - syn_d2)*dt/tau_d2 - syn_f2 * syn_d2 * spk_rec[:,t,:].unsqueeze(2) #comment if no stp
        new_syn_f2 = syn_f2 + (U2 - syn_f2)*dt/tau_f2 + U2 *(1 - syn_f2) * spk_rec[:,t,:].unsqueeze(2)    #comment if no stp   
        
        syn_d2 = new_syn_d2 #comment if no stp
        syn_f2 = new_syn_f2 #comment if no stp

        flt = new_flt
        out = new_out

        out_rec.append(out)

    out_rec = torch.stack(out_rec,dim=1)
    other_recs = [mem_rec, spk_rec]
    
    #del inputs
    #torch.cuda.empty_cache()  # Free up GPU memory

    return out_rec, other_recs

def train(x_data, y_data, lr=1e-3, nb_epochs=10):
    
    # Setup optimizer    
    # params = [w1,w2]
    # optimizer = torch.optim.Adamax(params, lr=lr, betas=(0.9,0.999))
    global loss_hist, Test_Acc, Test_Acc_Rev, x_local, y_local, m, output, spks

    param_list1 = [w1, w2]
    param_list2 = [U1, U2]
    param_list3 = [tau_d1, tau_f1, tau_d2, tau_f2]

    optimizer = torch.optim.Adamax([
        {'params': param_list1, 'lr': lr},
        {'params': param_list2, 'lr': lr*0.1},
        {'params': param_list3, 'lr': lr*50},
    ])

    log_softmax_fn = nn.LogSoftmax(dim=1)
    loss_fn = nn.NLLLoss()
    
    loss_hist = []
    Test_Acc  = []
    Test_Acc_Rev  = []

    var = {}
    test_acc = compute_classification_accuracy(x_test,y_test)
    print("\t\t\t\t\t\t\tTest accuracy init: %.3f"%(test_acc))
    
    test_acc_rev = compute_classification_accuracy_reverse(x_test,y_test)        
    print("\t\t\t\t\t\t\tTest accuracy Reverse: %.3f"%(test_acc_rev))
    
    var['Test_Acc0'] = test_acc
    var['Test_Acc_Rev0'] = test_acc_rev


    for e in range(nb_epochs):
        starttime = time.time()
        
        local_loss = []
        for x_local, y_local in sparse_data_generator_from_hdf5_spikes(x_data, y_data, batch_size, nb_steps, nb_inputs, max_time):
            #output,recs = run_snn(x_local.cpu().to_dense().to(device))
            output,recs = run_snn(x_local.to_dense())

            _,spks=recs
            # m,_=torch.max(output,1)
            # log_p_y = log_softmax_fn(m)

            m = torch.sum(output,dim=1) # max over time
            log_p_y = log_softmax_fn(m)

            
            # Here we set up our regularizer loss
            # The strength paramters here are merely a guess and there should be ample room for improvement by
            # tuning these paramters.
            reg_loss = 1e-6*torch.sum(spks) # L1 loss on total number of spikes
            reg_loss += 5e-6*torch.mean(torch.sum(torch.sum(spks,dim=0),dim=0)**2) # L2 loss on spikes per neuron
            
            # Here we combine supervised loss and the regularizer
            y_local = y_local.to(torch.int64)  #DVB

            loss_val = loss_fn(log_p_y, y_local) + reg_loss

            optimizer.zero_grad()
            loss_val.backward()
            optimizer.step()
            
            with torch.no_grad():
                U1.clamp_(U_clip[0],U_clip[1])
                tau_f1.clamp_(tau_clip[0],tau_clip[1])
                tau_d1.clamp_(tau_clip[0],tau_clip[1])

                U2.clamp_(U_clip[0],U_clip[1])
                tau_f2.clamp_(tau_clip[0],tau_clip[1])
                tau_d2.clamp_(tau_clip[0],tau_clip[1])

            
            local_loss.append(loss_val.item())

        mean_loss = np.mean(local_loss)
        #live_plot(loss_hist)
        loss_hist.append(mean_loss)
               
        test_acc = compute_classification_accuracy(x_test,y_test)
        Test_Acc.append(test_acc)        
        print("Epoch %i: loss=%.5f | time =%4.3f"%(e+1,mean_loss,time.time()-starttime))
        print("\t\t\t\t\t\t\tTest accuracy: %.3f"%(test_acc))
        
        test_acc_rev = compute_classification_accuracy_reverse(x_test,y_test)
        Test_Acc_Rev.append(test_acc_rev)        
        print("Epoch %i: loss=%.5f | time =%4.3f"%(e+1,mean_loss,time.time()-starttime))
        print("\t\t\t\t\t\t\tTest accuracy Reverse: %.3f"%(test_acc_rev))
        
        ## SAVE
        
        var['Test_Acc'] = Test_Acc
        var['Test_Acc_Rev'] = Test_Acc_Rev
        var['Loss']     = loss_hist
        var['w1']     = w1.detach().cpu().numpy()
        var['w2']     = w2.detach().cpu().numpy()
        var['U1']     = U1.detach().cpu().numpy()
        var['tau_d1'] = tau_d1.detach().cpu().numpy()
        var['tau_f1'] = tau_f1.detach().cpu().numpy()
        var['U2']     = U2.detach().cpu().numpy()
        var['tau_d2'] = tau_d2.detach().cpu().numpy()
        var['tau_f2'] = tau_f2.detach().cpu().numpy()
        var['output'] = output.detach().cpu().numpy()        
        var['U1_0']     = U1_0
        var['tau_d1_0'] = tau_d1_0
        var['tau_f1_0'] = tau_f1_0
        var['U2_0']     = U2_0
        var['tau_d2_0'] = tau_d2_0
        var['tau_f2_0'] = tau_f2_0
        
        cwd =os.getcwd()
        out_dir = os.path.join(cwd, 'models')
        fname = filename + '_' + '.mat'
        scipy.io.savemat(os.path.join(out_dir, fname), var)

    return loss_hist, output, recs

#@torch.no_grad()        
def compute_classification_accuracy(x_data, y_data):
    """ Computes classification accuracy on supplied data in batches. """
    accs = []
    for x_local, y_local in sparse_data_generator_from_hdf5_spikes(x_data, y_data, batch_size, nb_steps, nb_inputs, max_time, shuffle=False):
       # output,_ = run_snn(x_local.cpu().to_dense().to(device))
        output,_ = run_snn(x_local.to_dense())

        # m,_= torch.max(output,1) # max over time

        m = torch.sum(output,dim=1) # max over time

        _,am=torch.max(m,1)      # argmax over output units
        tmp = np.mean((y_local==am).detach().cpu().numpy()) # compare to labels
        accs.append(tmp)
    return np.mean(accs)

#@torch.no_grad()
def compute_classification_accuracy_reverse(x_data, y_data):
    """ Computes classification accuracy on supplied data in batches. """
    accs = []
    for x_local, y_local in sparse_data_generator_from_hdf5_spikes(x_data, y_data, batch_size, nb_steps, nb_inputs, max_time, shuffle=False):
        #output,_ = run_snn(torch.flip(x_local.cpu().to_dense().to(device),dims = [1]))
        output,_ = run_snn(torch.flip(x_local.to_dense(),dims = [1]))
       # m,_= torch.max(output,1) # max over time
        m = torch.sum(output, dim=1)  # sum over time
        _,am=torch.max(m,1)      # argmax over output units
        tmp = np.mean((y_local==am).detach().cpu().numpy()) # compare to labels
        accs.append(tmp)
    return np.mean(accs)

for exp in range(experiments):
#for exp in range(2,experiments):

    
    seed = seed0 + exp
    
    np.random.seed(seed)
    torch.manual_seed(seed)
 
    print("\t\t\t\t EXPERIMENT number: %i"%(exp))    

    weight_scale = 0.01 # 0.2 * 0.05 #IT CRASHES WHEN just 0.2 but performances for no STP is way lower.
    
    filename = 'SpyTorchSTP_seed_'+str(seed)+'_nhid'+str(nb_hidden)+'_batch'+str(batch_size)+ \
     '_EXP'+str(exp)+'_w'+str(weight_scale)+'_nb_steps'+str(nb_steps)+'_fixedSTP_400t_'
    
    w1 = torch.empty((nb_inputs, nb_hidden),  device=device, dtype=dtype, requires_grad=True)
    torch.nn.init.normal_(w1, mean=0.0, std=weight_scale/np.sqrt(nb_inputs))
    # torch.nn.init.xavier_normal_(w1,gain=0.1)
    
    w2 = torch.empty((nb_hidden, nb_outputs), device=device, dtype=dtype, requires_grad=True)
    torch.nn.init.normal_(w2, mean=0.0, std=weight_scale/np.sqrt(nb_hidden))
    # torch.nn.init.xavier_normal_(w2,gain=0.1)
    
    U1 = torch.empty((nb_inputs, nb_hidden), device=device, dtype=dtype, requires_grad=False) #false if fixed or no STP
    torch.nn.init.uniform_(U1, 0.05, 0.95)
    U1_0 = U1.detach().cpu().clone().numpy()
    tau_f1 = torch.empty((nb_inputs, nb_hidden), device=device, dtype=dtype, requires_grad=False)
    torch.nn.init.uniform_(tau_f1, 0.05, 0.5)
    tau_f1_0 = tau_f1.detach().cpu().clone().numpy()
    tau_d1 = torch.empty((nb_inputs, nb_hidden), device=device, dtype=dtype, requires_grad=False)
    torch.nn.init.uniform_(tau_d1, 0.05, 0.5)
    tau_d1_0 = tau_d1.detach().cpu().clone().numpy()
    
    U2 = torch.empty((nb_hidden, nb_outputs), device=device, dtype=dtype, requires_grad=False)
    torch.nn.init.uniform_(U2, 0.05, 0.95)
    U2_0 = U2.detach().cpu().clone().numpy()
    tau_f2 = torch.empty((nb_hidden, nb_outputs), device=device, dtype=dtype, requires_grad=False)
    torch.nn.init.uniform_(tau_f2, 0.05, 0.5)
    tau_f2_0 = tau_f2.detach().cpu().clone().numpy()
    tau_d2 = torch.empty((nb_hidden, nb_outputs), device=device, dtype=dtype, requires_grad=False)
    torch.nn.init.uniform_(tau_d2, 0.05, 0.5)
    tau_d2_0 = tau_d2.detach().cpu().clone().numpy()
    
    with torch.no_grad():
        U1.clamp_(U_clip[0],U_clip[1])
        tau_f1.clamp_(tau_clip[0],tau_clip[1])
        tau_d1.clamp_(tau_clip[0],tau_clip[1])
        U2.clamp_(U_clip[0],U_clip[1])
        tau_f2.clamp_(tau_clip[0],tau_clip[1])
        tau_d2.clamp_(tau_clip[0],tau_clip[1])
    
    
    # v1 = torch.empty((nb_hidden, nb_hidden), device=device, dtype=dtype, requires_grad=True)
    # torch.nn.init.normal_(v1, mean=0.0, std=weight_scale/np.sqrt(nb_hidden))
    
    print("init done")
    

    loss_hist, output, recs = train(x_train, y_train, lr=2e-4, nb_epochs=nb_epochs)
    
    
    
    ## SAVE
    var = {}
    var['Test_Acc'] = Test_Acc
    var['Test_Acc_Rev'] = Test_Acc_Rev
    var['Loss']     = loss_hist
    var['w1']     = w1.detach().cpu().numpy()
    var['w2']     = w2.detach().cpu().numpy()
    var['U1']     = U1.detach().cpu().numpy()
    var['tau_d1'] = tau_d1.detach().cpu().numpy()
    var['tau_f1'] = tau_f1.detach().cpu().numpy()
    var['U2']     = U2.detach().cpu().numpy()
    var['tau_d2'] = tau_d2.detach().cpu().numpy()
    var['tau_f2'] = tau_f2.detach().cpu().numpy()
    var['output'] = output.detach().cpu().numpy()
    var['U1_0']     = U1_0
    var['tau_d1_0'] = tau_d1_0
    var['tau_f1_0'] = tau_f1_0
    var['U2_0']     = U2_0
    var['tau_d2_0'] = tau_d2_0
    var['tau_f2_0'] = tau_f2_0
    
    cwd =os.getcwd()
    out_dir = os.path.join(cwd, 'models')
    fname = filename + '_' + '.mat'
    scipy.io.savemat(os.path.join(out_dir, fname), var)


if 0 : 
    def get_mini_batch(x_data, y_data, shuffle=False):
        for ret in sparse_data_generator_from_hdf5_spikes(x_data, y_data, batch_size, nb_steps, nb_inputs, max_time, shuffle=shuffle):
            return ret 
    
    x_batch, y_batch = get_mini_batch(x_test, y_test)
    output, other_recordings = run_snn(x_batch.to_dense())
    mem_rec, spk_rec = other_recordings
    
    fig=plt.figure(dpi=100)
    plot_voltage_traces(output)
    
    nb_plt = 4
    gs = GridSpec(1,nb_plt)
    fig= plt.figure(figsize=(7,3),dpi=150)
    for i in range(nb_plt):
        plt.subplot(gs[i])
        plt.imshow(spk_rec[i].detach().cpu().numpy().T,cmap=plt.cm.gray_r, origin="lower" )
        if i==0:
            plt.xlabel("Time")
            plt.ylabel("Units")
    
        sns.despine()