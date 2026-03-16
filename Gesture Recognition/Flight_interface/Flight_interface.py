

# =============================================================================
#  SENIOR DESIGN: DRONE FLIGHT INTERFACE (INFERENCE MODULE)
#  File: flight_inference.py (Execution Layer)
# =============================================================================
#  SYSTEM OVERVIEW:
#  1. PURPOSE: This script loads the "trained brain" (checkpoint) so we can
#     make real-time decisions without retraining.
#  2. OPERATION:
#     - Builds the Transformer architecture (1D or 2D) based on config.
#     - Loads the 'model.chkpt' file (saved from Folder 2).
#     - Returns a ready-to-use model object.
#  3. DRONE CONNECTION:
#     - The Main Flight Loop calls this function once at startup.
#     - During flight: Live Sensor Data -> This Model -> Gesture Command -> DJI SDK.
# =============================================================================
#  ORIGINAL SOURCE: Zhou et al. (Transfer Learning Project)
#  MODIFIED FOR: CSU Senior Design Spring 2026
# =============================================================================

import torch
from tqdm import tqdm
# -*- coding: utf-8 -*-


import torch
from tqdm import tqdm

import numpy as np
import os, random, time



from signTrans.Models import (
                    Transformer, 
                    Transformer2d, 
                    Transformer_test,
                    )

from signTrans.utils import (
                    load_cfg,
                    cal_cdf,
                    )


from signTrans.batch import Batch
from signTrans.iter import make_iter





def load_model(opt, device, load=True):
    
    

    if opt['model_type'] == '1d':
        model = Transformer(
            
            opt['src_vocab_size'],
            opt['trg_vocab_size'],
            
            src_pad_idx=None,
            trg_pad_idx=None, 
            
            trg_emb_prj_weight_sharing=opt['proj_share_weight'],
            emb_src_trg_weight_sharing=opt['embs_share_weight'],
            
            d_k=opt['d_k'],
            d_v=opt['d_v'],
            
            d_model=opt['d_model'],
            d_word_vec=opt['d_model'],
            d_hidden=opt['d_hidden'],
            
            n_layers=opt['n_layers'],
            n_heads=opt['n_heads'],
            dropout=opt['dropout'],
            scale_emb_or_prj=opt['scale_emb_or_prj'],
            
            n_position=opt['n_position'],
            
            src_is_text=opt['src_is_text'],
            ).to(device)
    elif opt['model_type'] == '2d':

        model = Transformer2d(    
            opt['src_vocab_size'],
            opt['trg_vocab_size'],
            
            src_pad_idx=None,
            trg_pad_idx=None, 
            
            trg_emb_prj_weight_sharing=opt['proj_share_weight'],
            emb_src_trg_weight_sharing=opt['embs_share_weight'],
            
            d_k=opt['d_k'],
            d_v=opt['d_v'],
            
            d_model=opt['d_model'],
            d_word_vec=opt['d_model'],
            d_hidden=opt['d_hidden'],
            
            n_layers=opt['n_layers'],
            n_heads=opt['n_heads'],
            dropout=opt['dropout'],
            scale_emb_or_prj=opt['scale_emb_or_prj'],
            
            n_position=opt['n_position'],
            
            src_is_text=opt['src_is_text'],
            ).to(device)

    elif opt['model_type'] == 'Transformer_test':

        model = Transformer_test(    
            opt['src_vocab_size'],
            opt['trg_vocab_size'],
            
            src_pad_idx=None,
            trg_pad_idx=None, 
            
            trg_emb_prj_weight_sharing=opt['proj_share_weight'],
            emb_src_trg_weight_sharing=opt['embs_share_weight'],
            
            d_k=opt['d_k'],
            d_v=opt['d_v'],
            
            d_model=opt['d_model'],
            d_word_vec=opt['d_model'],
            d_hidden=opt['d_hidden'],
            
            n_layers=opt['n_layers'],
            n_heads=opt['n_heads'],
            dropout=opt['dropout'],
            scale_emb_or_prj=opt['scale_emb_or_prj'],
            
            n_position=opt['n_position'],
            
            src_is_text=opt['src_is_text'],
            ).to(device)

    
    if load:    
        model_path = os.path.join(opt['output_dir'], 'model.chkpt')
        checkpoint = torch.load(model_path, map_location=device) 
        model.load_state_dict(checkpoint['model'])
        print('[Info] Trained model state loaded.')
        return model
    else:
        print('[Info] Model created.')
        return model
