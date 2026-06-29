# !/usr/bin/env python
# -*- coding:utf-8 -*-
"""
# @FileName  :data_utils.py
# @Time      :2024/4/12 12:04
# @Author    :Chen
"""
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch
from torch.utils.data import Dataset
from operator import itemgetter
import os
import pickle
import numpy as np
#import os
import random
from scipy.signal import resample



class my_dataset_contrastive(Dataset): # carregamento de dados
    def __init__(self, phase, path, dataset, lead_number, fra=1):
        self.data_path = path # caminho do diretório base
        self.dataset_name = dataset # nome do dataset, chapman no caso
        self.phase = phase # treinamento ou validação
        self.fra = fra # número de frames??
        input_array, output_array = self.load_raw_inputs_and_outputs()
        input_array, output_array, pid_array = self.retrieve_classifal_data(input_array, output_array)
        self.input_array = input_array
        self.label_array = output_array
        self.pids = pid_array
        self.phase = phase
        self.lead_number = lead_number


    def load_raw_inputs_and_outputs(self):
        if self.fra < 1 and self.phase == 'train':
            with open(os.path.join(self.data_path, self.dataset_name, 'frames_phases_train_%s.pkl' % (str(self.fra))), 'rb') as f:
                data = pickle.load(f)
        else:
            with open(os.path.join(self.data_path, self.dataset_name, 'frames_phases_%s.pkl' % (self.phase)),
                      'rb') as f:
                data = pickle.load(f)

        return data

    def retrieve_classifal_data(self, input_array, output_array):
        pid_list = list(input_array)
        inputs = []
        outputs = []
        pids = []
        for pid in pid_list:
            inputs.append(input_array[pid])
            outputs.append(output_array[pid])
            if self.dataset_name in ['chapman', 'chapman_denoised', 'chapman_reduced', 'pdb']:
                pids.append(pid)
            elif self.dataset_name in ['physionet2020', 'ptb_xl']:
                pids.append(pid.split('_')[0])
        inputs = np.array(inputs)
        outputs = np.array(outputs)
        pids = np.array(pids)
        return inputs, outputs, pids


    def normalize_frame(self,frame):
        if isinstance(frame,np.ndarray):
            frame = (frame - np.min(frame))/(np.max(frame) - np.min(frame) + 1e-8)
        elif isinstance(frame, torch.Tensor):
            frame = (frame - torch.min(frame))/(torch.max(frame) - torch.min(frame) + 1e-8)
        return frame


    def __getitem__(self, index):
        input_frame = self.input_array[index]
        label = self.label_array[index]
        pid = self.pids[index]
        label = torch.tensor(label, dtype=torch.float)

        if input_frame.dtype != float:
            input_frame = np.array(input_frame, dtype=float)
        frame = torch.tensor(input_frame, dtype=torch.float).unsqueeze(0)
        frame_views = torch.empty(1, 2048, 2*self.lead_number)
        n = 0
        for lead in range(frame.shape[1]):
            start = 0
            for i in range(2):
                current_view = frame[0, lead, start:start + 2048]
                current_view = self.normalize_frame(current_view)
                frame_views[0, :, n] = current_view
                start += 2048
                n += 1

        return frame_views, label, pid

    def __len__(self):
        return len(self.input_array)

def obtain_contrastive_loss(latent_embeddings, lead_number):
    loss = 0.0
    n = 0
    # note: losses are calculated independently for each channel, and then averaged across channels
    for i in range(lead_number): # lead_number channels (1 positive pair per channel)
        view1_array = latent_embeddings[:, :, 2*i]  # (BxH) - positive pair of same channel
        view2_array = latent_embeddings[:, :, 2*i+1]  # (BxH)
        norm1_vector = view1_array.norm(dim=1).unsqueeze(0)
        norm2_vector = view2_array.norm(dim=1).unsqueeze(0)
        sim_matrix = torch.mm(view1_array, view2_array.transpose(0, 1)) # similarity (close) between half signal of every batch sample
        norm_matrix = torch.mm(norm1_vector.transpose(0, 1), norm2_vector) # norm multiplication (open) for every batch combination
        temperature = 0.1
        argument = sim_matrix / (norm_matrix * temperature) # argument for exponential (matrix form, repeats combinations)
        sim_matrix_exp = torch.exp(argument)
        diag_elements = torch.diag(sim_matrix_exp) # similarity between positive pairs
        triu_sum = torch.sum(sim_matrix_exp, 1) # also sums over diagonal elements once
        tril_sum = torch.sum(sim_matrix_exp, 0) # also sums over diagonal elements once

        # by summing both, the denominator is correct (2B sums), but the numerator must be doubled also

        # sums twice because each positive pair is counted once in the row sum and once in the column sum, but we only want to count it once in the denominator
        loss += -torch.mean(torch.log(diag_elements / (triu_sum)))
        loss += -torch.mean(torch.log(diag_elements / (tril_sum)))

        n += 2
    loss = loss/n
    return loss

# implementation of pearson corr
def pearson_corr(x):
    # Centering the data
    mean_x = torch.mean(x, dim=1, keepdim=True)
    vx = x - mean_x
    
    # Calculating standard deviation
    cov = torch.mm(vx, vx.t()) / (x.size(1) - 1)
    d = torch.diag(cov) + 1e-8 # add small value to avoid division by zero
    
    # Correlation matrix
    corr = cov / torch.sqrt(torch.outer(d, d))
    return corr

def cossine_sim(input_array):

    input_norm_vector = input_array.norm(dim=1).unsqueeze(0) # get norm per channel, transform into 2D array (1 x channels)
    input_sim_matrix = torch.mm(input_array, input_array.transpose(0, 1)) # similarity matrix of input, 
    input_norm_matrix = torch.mm(input_norm_vector.transpose(0, 1), input_norm_vector) # combination of all norms (open multiplication)
    input_matrix = input_sim_matrix / (input_norm_matrix + 1e-8) # normalize similarities

    return input_matrix

def obtain_lead_loss(inputs, latent_embeddings, para_dict, b, labels, save=False):
    loss = 0.0
    n = 0
    inputs = inputs.squeeze(dim=1)
    dict = {} # para salvar resultados de correlação
    for patient in range(inputs.shape[0]): # for each batch sample
        input_data = inputs[patient, :, :].transpose(0, 1) # put it in lead x signal format
        latent_data = latent_embeddings[patient, :, :].transpose(0, 1) # do the same for the latent embedding
        for i in range(2): # for each view (positive pair) of the same channel
            input_array = input_data[i::2, :] # first half of input array
            latent_array = latent_data[i::2, :] # first half of latent array
            if para_dict['use_cross_correlation']:
                # calculating pearson correlation between channels
                input_matrix = pearson_corr(input_array) # correlation matrix of input array, (channels x channels)
                latent_matrix = pearson_corr(latent_array) # do the same for latent array
            else:
                input_matrix = cossine_sim(input_array)
                latent_matrix = cossine_sim(latent_array)
                # input_norm_vector = input_array.norm(dim=1).unsqueeze(0) # get norm per channel, transform into 2D array (1 x channels)
                # input_sim_matrix = torch.mm(input_array, input_array.transpose(0, 1)) # similarity matrix of input, 
                # input_norm_matrix = torch.mm(input_norm_vector.transpose(0, 1), input_norm_vector) # combination of all norms (open multiplication)
                # input_matrix = input_sim_matrix / (input_norm_matrix + 1e-8) # normalize similarities
                # latent_norm_vector = latent_array.norm(dim=1).unsqueeze(0) # do the same for latent array
                # latent_sim_matrix = torch.mm(latent_array, latent_array.transpose(0, 1))
                # latent_norm_matrix = torch.mm(latent_norm_vector.transpose(0, 1), latent_norm_vector)
                # latent_matrix = latent_sim_matrix / (latent_norm_matrix + 1e-8)
            # calculate distances with similarity calculated
            input_distance = torch.reshape(input_matrix, (-1,))
            latent_distance = torch.reshape(latent_matrix, (-1,))
            loss += torch.nn.functional.mse_loss(input_distance, latent_distance)

            # salva matriz de correlação - como vetor único
            if save:
                dict[f'sample{patient}_pp{i}_'+str(labels[patient].cpu().detach().numpy())] = input_distance.cpu().detach().numpy()

        n += 1
    loss = loss/n
    if save: # salvo matrizes em loical apropriado
        target_dir = os.path.join(para_dict['model_results'], f'{para_dict["dataset_name"]}/matrices', f'{b}_lead_loss_matrices.pkl')
        #if not(os.path.exists(target_dir)):
        os.makedirs(os.path.dirname(target_dir), exist_ok=True)
        pickle.dump(dict, open(target_dir, 'wb'))
    return loss




