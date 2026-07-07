# !/usr/bin/env python
# -*- coding:utf-8 -*-
"""
# @FileName  :main_chapman.py
# @Time      :2024/4/2 8:29
# @Author    :Chen
"""
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import torch
import data_utils as du
from torch.utils.data import DataLoader
import model_utils as mu
import torch.optim as optim
from tqdm import tqdm
import copy
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, cohen_kappa_score

def setup_seed(seed=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed)

# performs self supervised training
def single_contrastive(phase, dataloader, model, optimizer, para_dict):
    running_loss = 0.0
    running_cl_loss = 0.0
    running_lead_loss = 0.0
    n = 0
    for b, (inputs, labels, pids) in enumerate(dataloader[phase]):
        inputs, labels = inputs.to(para_dict['device']), labels.to(para_dict['device'])
        if "train" in phase:
            _, outputs = model(inputs) # saida de toda a arquitetura de SSL
            cl_loss = du.obtain_contrastive_loss(outputs, para_dict['lead_number']) # mapeado (XENT)
            lead_loss = du.obtain_lead_loss(inputs, outputs, para_dict, b, labels)
            if para_dict['use_lead_loss']:
                loss = 0.5*cl_loss + 0.5*lead_loss
            else:
                loss = cl_loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        else:
            with torch.no_grad():
                _, outputs = model(inputs)
                cl_loss = du.obtain_contrastive_loss(outputs, para_dict['lead_number'])
                lead_loss = du.obtain_lead_loss(inputs, outputs, para_dict, b, labels)
                loss = 0.5*cl_loss + 0.5*lead_loss
        running_cl_loss += cl_loss
        running_lead_loss += lead_loss
        running_loss += loss
        n += 1
    epoch_loss = running_loss / n
    epoch_cl_loss = running_cl_loss / n
    epoch_lead_loss = running_lead_loss / n
    return epoch_loss.cpu().detach().numpy(), epoch_cl_loss.cpu().detach().numpy(), epoch_lead_loss.cpu().detach().numpy()

# performs supervised training
def single_linear(phase, dataloader, model, optimizer, para_dict):
    running_loss = 0.0
    n = 0
    outputs_list = []
    labels_list = []
    if para_dict['dataset_name'] in ['chapman', 'chapman_denoised', 'chapman_reduced']:
        lf = torch.nn.CrossEntropyLoss()
    elif para_dict['dataset_name'] in ['physionet2020', 'ptb_xl']:
        lf = torch.nn.BCEWithLogitsLoss()
    for inputs, labels, pids in dataloader[phase]:
        inputs, labels = inputs.to(para_dict['device']), labels.to(para_dict['device'])
        if "train" in phase:
            outputs = model(inputs)
            loss = lf(outputs, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        else:
            with torch.no_grad():
                outputs = model(inputs)
                loss = lf(outputs, labels)

        outputs_list.append(outputs.cpu().detach().numpy())
        labels_list.append(labels.cpu().detach().numpy())
        running_loss += loss
        n += 1

    epoch_loss = running_loss / n
    outputs_list = np.concatenate(outputs_list) # outputs the logits, not final decision
    inferred_list = outputs_list.argmax(axis=1) # choosing of the actual class
    # inferred_list = outputs_list - np.max(outputs_list, axis=1, keepdims=True) # choosing of the actual class
    # inferred_list = np.where(inferred_list == 0, 1, 0) # defines 1 class per sample, as we should
    labels_list = np.concatenate(labels_list) # true labels, in one-hot format
    labels_1d = labels_list.argmax(axis=1) # true labels, in 1d format
    # ohe = LabelBinarizer() # redundante
    # labels_ohe = ohe.fit_transform(labels_list)
    all_auc = []
    # cálculo de bacc e kappa é direto, pois biblioteca trata multi-classes internamente
    acc = balanced_accuracy_score(labels_1d, inferred_list, adjusted=False)
    kappa = cohen_kappa_score(labels_1d, inferred_list)
    # calcula auroc individualmente para cada uma das classes, depois faz-se a média
    for i in range(labels_list.shape[1]):
        auc = roc_auc_score(labels_list[:, i], outputs_list[:, i])
        all_auc.append(auc)
    # mean over all aurocs and balanced accuracy (recalls)
    epoch_auroc = np.mean(all_auc)
    epoch_acc = acc
    epoch_kappa = kappa
    return epoch_loss.cpu().detach().numpy(), epoch_auroc, epoch_acc, epoch_kappa


def cl_train(para_dict):
    # 训练无监督模型
    print('task: CL')
    phases = ['train', 'val'] # define as duas fases
    dataset = {phase: du.my_dataset_contrastive(phase, para_dict['basepath_to_data'], 
                                    para_dict['dataset_name'], para_dict['lead_number']) for phase in phases}
    dataloader = {phase: DataLoader(dataset[phase], batch_size=para_dict['batch_size'], shuffle=para_dict['shuffles'][phase], drop_last=False) for phase in phases}
    if para_dict['model_name'] == 'CNN':
        model = mu.CNN(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'AlexNet':
        model = mu.AlexNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'VGG':
        model = mu.VGG(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'ResNet':
        model = mu.ResNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    optimizer = optim.Adam(list(model.parameters()), lr=para_dict['lr'], weight_decay=0)
    stop_counter = 0
    best_loss = float('inf')
    with tqdm(range(para_dict['max_epochs']), dynamic_ncols=True) as tqdmEpochs:
        for epoch in tqdmEpochs:
            if stop_counter > para_dict['patience']:
                break
            for phase in phases:
                if phase == 'train':
                    model.train()
                elif phase == 'val':
                    model.eval()

                epoch_loss, epoch_cl_loss, epoch_lead_loss = single_contrastive(phase, dataloader, model, optimizer, para_dict)
                if phase == 'train':
                    train_loss = epoch_loss
                    train_cl_loss = epoch_cl_loss
                    train_lead_loss = epoch_lead_loss
                elif phase == 'val':
                    val_loss = epoch_loss
                    val_cl_loss = epoch_cl_loss
                    val_lead_loss = epoch_lead_loss

                if phase == 'val' and epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_model_wts = copy.deepcopy((model.state_dict()))
                    torch.save(best_model_wts, os.path.join(para_dict['save_path_dir'], 'pretrained_weight'))
                    stop_counter = 0
                elif phase == 'val' and epoch_loss >= best_loss:
                    stop_counter += 1
            tqdmEpochs.set_postfix(ordered_dict={
                "l": '%.2f' % train_loss + ',%.2f' % train_cl_loss + ',%.2f' % val_loss + ',%.2f' % val_cl_loss,
                'b': '%.2f' % best_loss,
                's': stop_counter
            })


def linear_train(para_dict):
    # 训练线性评估模型
    print('task: Linear')
    phases = ['train', 'val']
    dataset = {phase: du.my_dataset_contrastive(phase, para_dict['basepath_to_data'],  para_dict['dataset_name'], para_dict['lead_number']) for phase in phases}
    dataloader = {phase: DataLoader(dataset[phase], batch_size=para_dict['batch_size'], shuffle=para_dict['shuffles'][phase], drop_last=False) for phase in phases}

    if para_dict['model_name'] == 'CNN':
        model = mu.CNN(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'AlexNet':
        model = mu.AlexNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'VGG':
        model = mu.VGG(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'ResNet':
        model = mu.ResNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    # after pre-training, we just load weights
    if para_dict['load_weights']:
        model.load_state_dict(torch.load(os.path.join(para_dict['save_path_dir'], 'pretrained_weight')))
    if para_dict['frozen']:
        for param in model.parameters():  # freeze representation weights
            param.requires_grad_(False)
    model.to(para_dict['device'])
    """ Load Second Model for Classification """ # cabeça linear preditiva
    model = mu.SeNet(model, para_dict['noutputs'], para_dict['embedding_dim'], para_dict['lead_number']).to(para_dict['device'])
    optimizer = optim.Adam(list(model.parameters()), lr=para_dict['lr'], weight_decay=0)
    stop_counter = 0
    best_loss = float('inf')
    with tqdm(range(para_dict['max_epochs']), dynamic_ncols=True) as tqdmEpochs:
        for epoch in tqdmEpochs:
            if stop_counter > para_dict['patience']:
                break
            for phase in phases:
                if phase == 'train':
                    model.train()
                elif phase == 'val':
                    model.eval()
                epoch_loss, epoch_roc, epoch_acc, epoch_kappa = single_linear(phase, dataloader, model, optimizer, para_dict)
                if phase == 'train':
                    train_loss = epoch_loss
                    train_roc = epoch_roc
                    train_acc = epoch_acc
                    train_kappa = epoch_kappa
                elif phase == 'val':
                    val_loss = epoch_loss
                    val_roc = epoch_roc
                    val_acc = epoch_acc
                    val_kappa = epoch_kappa

                if phase == 'val' and epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_model_wts = copy.deepcopy((model.state_dict()))
                    torch.save(best_model_wts, os.path.join(para_dict['save_path_dir'], 'line_weight'))
                    stop_counter = 0
                elif phase == 'val' and epoch_loss >= best_loss:
                    stop_counter += 1
            tqdmEpochs.set_postfix(ordered_dict={
                "l": '%.2f' % train_loss + ',%.2f' % train_roc + ',%.2f' % train_acc + ',%.2f' % train_kappa + ',\
                      %.2f' % val_loss + ',%.2f' % val_roc + ',%.2f' % val_acc + ',%.2f' % val_kappa,
                'b': '%.2f' % best_loss,
                's': stop_counter
            })


def linear_test(para_dict): # avaliar o formato do dado
    phases = ['test', ]
    dataset = {phase: du.my_dataset_contrastive(phase, para_dict['basepath_to_data'],  para_dict['dataset_name'], para_dict['lead_number']) for phase in phases}
    dataloader = {phase: DataLoader(dataset[phase], batch_size=para_dict['batch_size'], shuffle=para_dict['shuffles'][phase], drop_last=False) for phase in phases}

    if para_dict['model_name'] == 'CNN':
        model = mu.CNN(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'AlexNet':
        model = mu.AlexNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'VGG':
        model = mu.VGG(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'ResNet':
        model = mu.ResNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    # salva matrizes de correlação
    for b, (inputs, labels, pids) in enumerate(dataloader[phases[0]]):
        inputs, labels = inputs.to(para_dict['device']), labels.to(para_dict['device'])
        _, outputs = model(inputs) # saida de toda a arquitetura de SSL
        _ = du.obtain_lead_loss(inputs, outputs, para_dict, b, labels, save=True) # salva matrizes de correlação
    # adiciona cabeça linear
    model = mu.SeNet(model, para_dict['noutputs'], para_dict['embedding_dim'], para_dict['lead_number']).to(para_dict['device'])
    model.load_state_dict(torch.load(os.path.join(para_dict['save_path_dir'], 'line_weight')))
    optimizer = optim.Adam(list(model.parameters()), lr=para_dict['lr'], weight_decay=0)
    for phase in phases:
        model.eval()
        epoch_loss, epoch_roc, epoch_acc, epoch_kappa = single_linear(phase, dataloader, model, optimizer, para_dict)
        print('%.4f' % epoch_loss, '%.4f' % epoch_roc, '%.4f' % epoch_acc, '%.4f' % epoch_kappa)
    return epoch_roc


def finetune_train(para_dict):
    print('task: Finetune_' +para_dict['dataset_name'])
    phases = ['train', 'val']
    dataset = {phase: du.my_dataset_contrastive(phase, para_dict['basepath_to_data'],  para_dict['dataset_name'], para_dict['lead_number']) for phase in phases}
    dataloader = {phase: DataLoader(dataset[phase], batch_size=para_dict['batch_size'], shuffle=para_dict['shuffles'][phase],drop_last=False) for phase in phases}
    if para_dict['model_name'] == 'CNN':
        model = mu.CNN(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'AlexNet':
        model = mu.AlexNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'VGG':
        model = mu.VGG(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'ResNet':
        model = mu.ResNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    model.load_state_dict(torch.load(os.path.join(para_dict['save_path_dir'], 'pretrained_weight')))
    model.to(para_dict['device'])
    model = mu.SeNet(model, para_dict['noutputs'], para_dict['embedding_dim'], para_dict['lead_number']).to(para_dict['device'])
    optimizer = optim.Adam(list(model.parameters()), lr=para_dict['lr'], weight_decay=0)

    stop_counter = 0
    best_loss = float('inf')
    with tqdm(range(para_dict['max_epochs']), dynamic_ncols=True) as tqdmEpochs:
        for epoch in tqdmEpochs:
            if stop_counter > para_dict['patience']:
                break
            for phase in phases:
                if phase == 'train':
                    model.train()
                elif phase == 'val':
                    model.eval()
                epoch_loss, epoch_roc = single_linear(phase, dataloader, model, optimizer, para_dict)
                if phase == 'train':
                    train_loss = epoch_loss
                    train_roc = epoch_roc
                elif phase == 'val':
                    val_loss = epoch_loss
                    val_roc = epoch_roc

                if phase == 'val' and epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_model_wts = copy.deepcopy((model.state_dict()))
                    torch.save(best_model_wts, os.path.join(para_dict['save_path_dir'], para_dict['dataset_name']+'_weight'))
                    stop_counter = 0
                elif phase == 'val' and epoch_loss >= best_loss:
                    stop_counter += 1
            tqdmEpochs.set_postfix(ordered_dict={
                "l": '%.2f' % train_loss + ',%.2f' % train_roc + ',%.2f' % val_loss + ',%.2f' % val_roc,
                'b': '%.2f' % best_loss,
                's': stop_counter
            })


def finetune_test(para_dict):
    # 训练线性评估模型
    phases = ['test', ]
    dataset = {phase: du.my_dataset_contrastive(phase, para_dict['basepath_to_data'], para_dict['dataset_name'], para_dict['lead_number']) for phase in phases}
    dataloader = {phase: DataLoader(dataset[phase], batch_size=para_dict['batch_size'], shuffle=para_dict['shuffles'][phase], drop_last=False) for phase in phases}

    if para_dict['model_name'] == 'CNN':
        model = mu.CNN(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'AlexNet':
        model = mu.AlexNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'VGG':
        model = mu.VGG(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    elif para_dict['model_name'] == 'ResNet':
        model = mu.ResNet(embedding_dim=para_dict['embedding_dim'], device=para_dict['device']).to(
            para_dict['device'])
    model = mu.SeNet(model, para_dict['noutputs'], para_dict['embedding_dim'], para_dict['lead_number']).to(para_dict['device'])
    model.load_state_dict(torch.load(os.path.join(para_dict['save_path_dir'], para_dict['dataset_name']+'_weight')))
    optimizer = optim.Adam(list(model.parameters()), lr=para_dict['lr'], weight_decay=0)
    for phase in phases:
        model.eval()
        epoch_loss, epoch_roc = single_linear(phase, dataloader, model, optimizer, para_dict)
        print('%.4f' % epoch_loss, '%.4f' % epoch_roc)
    return epoch_roc


def main():
    # seed 0 = pré-treinamento original, com similaridade de cossenos
    # seed 1 = pré-treinamento chapman, original + chapman_reduced
    # seed 2 = pré-treinamento sem pearson + chapman_reduced
    # seed 3 = pré-treinamento, chapman denoised
    # seed 4 = pré-treinamento, chapman denoised, sem pearson
    # hiperparâmetros
    para_dict = {}
    para_dict['device'] = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu') # use first gpu if available
    para_dict['batch_size'] = 128
    para_dict['embedding_dim'] = 128
    para_dict['lead_number'] = 12
    para_dict['shuffles'] = {'train': True, 'val': False, 'test': False}
    para_dict['max_epochs'] = 400
    index = 1 # controle de dataset
    max_seed = 5 # testa cada combinação para 5 seeds distintas
    setup_seed(1)
    para_dict['basepath_to_data'] = os.path.join(os.getcwd(), 'IA753A')
    para_dict['model_results'] = os.path.join(os.getcwd(), 'IA753A/Results') # pasta para salvar resultados
    para_dict['lr'] = 1e-3
    para_dict['patience'] = 8 # quantas épocas percorrer sem melhora na validação antes de parar o treinamento
    para_dict['load_weights'] = True # se True, carrega pesos pré-treinados para treinamento linear e fine-tuning
    para_dict['frozen'] = True # se True, congela pesos do modelo pré-treinado para treinamento linear e fine-tuning
    para_dict['use_lead_loss'] = True # se true, utiliza loss de canais
    para_dict['use_cross_correlation'] = False # se true, substitui similaridade de cossenos por correlação de Pearson
    
    # combinações de experimentos
    frist_dataset_list = ['chapman', 'chapman_denoised', 'chapman_reduced', 'physionet2020', 'ptb_xl'][index:index + 1]
    #second_dataset_list = [['physionet2020', 'ptb_xl'], ['chapman', 'ptb_xl'], ['chapman', 'physionet2020']][index:index + 1]
    second_dataset_list = [['chapman'], ['chapman', 'ptb_xl'], ['chapman', 'physionet2020']][index:index + 1]
    #frist_noutputs = [4, 9, 5][index:index + 1] # número de classes de cada dataset
    frist_noutputs = [4, 4, 4, 9, 5][index:index + 1] # número de classes de cada dataset
    #second_noutputs_list = [[9, 5], [4, 5], [4, 9]][index:index + 1]
    second_noutputs_list = [[4], [4, 5], [4, 9]][index:index + 1]
    model_list = ['AlexNet', 'VGG', 'ResNet'][2:]

    # loop para cada combinação
    for first_dataset, frist_noutput, second_datasets, second_noutputs in zip(frist_dataset_list, frist_noutputs, second_dataset_list, second_noutputs_list):
        for model_name in model_list:
            para_dict['model_name'] = model_name
            for seed in range(4,max_seed):
                para_dict['dataset_name'] = first_dataset
                print(first_dataset, 'model_name=', para_dict['model_name'], 'seed: ', seed)
                # salva resultados por combinação e seed
                para_dict['save_path_dir'] = os.path.join('IA753A/Results', para_dict['dataset_name'], para_dict['model_name'], 'seed'+str(seed))
                if os.path.isdir(para_dict['save_path_dir']) == False:
                    os.makedirs(para_dict['save_path_dir'])

                # determino número de classes
                para_dict['noutputs'] = frist_noutput
                if seed > 5: # faço pré-treinamento (contrastive loss)
                    cl_train(para_dict)

                # faz treinamento
                if para_dict['dataset_name'] != 'pdb':
                    linear_train(para_dict)
                    epoch_roc = linear_test(para_dict)

                print(epoch_roc)

                # for second_dataset, second_noutput in zip(second_datasets, second_noutputs):
                #     para_dict['dataset_name'] = second_dataset
                #     para_dict['noutputs'] = second_noutput
                #     finetune_train(para_dict)
                #     epoch_roc = finetune_test(para_dict)

    return epoch_roc



if __name__ == "__main__":
    main()
