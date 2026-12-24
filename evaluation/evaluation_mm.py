import os
import json
import torch
import numpy as np
from time import time
import torch.distributed as dist
from tqdm import tqdm 
from torch.nn import functional as F
from evaluation_tools.caption_tools.pycocoevalcap.eval import COCOEvalCap
from evaluation_tools.caption_tools.pycocotools.coco import COCO
from evaluation_tools.vqa_tools.vqa import VQA
from evaluation_tools.vqa_tools.vqa_eval import VQAEval
from utils.logger import LOGGER
from utils.distributed import  all_gather_list, ddp_allgather
from utils.tool import NoOp
from easydict import EasyDict as edict
from utils.volume import volume_computation4,volume_computation3, volume_computation5, volume_computation, volume_computation_masked
import wandb


def evaluate_mm(model, val_dataloaders, run_cfg, global_step):

    eval_log = {}
    model.eval()
    for task, loader in val_dataloaders.items():
        LOGGER.info(f"evaluate on {task} task")
        val_log = evaluate_single(model, loader, task.split('--')[0], run_cfg, global_step,task.split('--')[1])
        eval_log[task] = val_log
    model.train()
    return eval_log


@torch.no_grad()
def evaluate_single(model, val_loader, task, run_cfg, global_step,dset_name):
    LOGGER.info("start running {} validation...".format(task))

    tasks = task.split('_')

    output_ls = []

    for task in tasks:
        if task.startswith('ret'):
            ret_dict = evaluate_ret(model, task, val_loader, global_step)
            output_ls.append(ret_dict)
        elif task.startswith('cap'):
            cap_dict = evaluate_cap(model, task, val_loader, run_cfg, global_step, dset_name)
            output_ls.append(cap_dict)
        elif task.startswith('qa'):
            qa_dict = evaluate_qa(model, task, val_loader, run_cfg, global_step, dset_name)
            output_ls.append(qa_dict)

    output_dict = {k:v for dic in output_ls for k,v in dic.items() }
    return output_dict

@torch.no_grad()
def evaluate_qa(model, tasks, eval_loader, run_cfg, global_step, dset_name):
    val_log = {}
    output_dir = os.path.join(run_cfg.output_dir,f'predict_answers')
    os.makedirs(output_dir,exist_ok=True)
    subtasks = tasks.split('%')[1:]
    groundtruth_answers=[]
    store_dict = {}
    for task in subtasks:
        store_dict[f'generated_answers_{task}'] = []

    if dist.get_rank() == 0:
        pbar = tqdm(total=len(eval_loader))
    else:
        pbar = NoOp()

    for batch in eval_loader:
        batch = edict(batch)
        ids = batch.ids
        groundtruth_answers += [j for i in batch.raw_answers for j in i]
      
        evaluation_dict = model(batch, tasks, compute_loss=False)

        for task in subtasks:
            store_dict[f'generated_answers_{task}'] += evaluation_dict[f'generated_answers_{task}']

        pbar.update(1)
        
    pbar.close()

    groundtruth_answers = [i for j in all_gather_list(groundtruth_answers)  for i in j]
    total_num = len(groundtruth_answers)
    LOGGER.info('total {} questions has been tested'.format(total_num))

    for task in subtasks:
        store_dict[f'generated_answers_{task}'] = [i for j in all_gather_list(store_dict[f'generated_answers_{task}'])  for i in j]

        if dist.get_rank()==0:
            pred_file = os.path.join(output_dir,f'step{global_step}_pred_{dset_name}_{task}.json')
            json.dump(store_dict[f'generated_answers_{task}'],open(pred_file,'w'))

        accurate_num = sum([store_dict[f'generated_answers_{task}'][i] == groundtruth_answers[i] for i in range(total_num)])
        accuracy = accurate_num / total_num
        val_log[f'vqa_{task}'] = {'accuracy':round(accuracy*100,2)} 

    return val_log



@torch.no_grad()
def evaluate_cap(model, tasks, eval_loader, run_cfg, global_step, dset_name):
    val_log = {}
    captioner_mode = model.config.captioner_mode
    generate_nums =  model.config.generate_nums
    result_folder = os.path.join(run_cfg.output_dir, f'results_test_{dset_name}')
    os.makedirs(result_folder, exist_ok=True)
    subtasks = tasks.split('%')[1:]
    store_dict = {}
    if captioner_mode:
        for task in subtasks:
            store_dict[f'generated_captions_{task}'] = {}

    else:
        for task in subtasks:
            store_dict[f'generated_captions_{task}'] = []


    if dist.get_rank() == 0:
        pbar = tqdm()
    else:
        pbar = NoOp()

  
    gen_idx = 0
    for batch in eval_loader:
        batch = edict(batch)
        ids = batch.ids
        evaluation_dict = model(batch, tasks, compute_loss=False)

        for task in subtasks:
            sents = evaluation_dict[f'generated_captions_{task}']       
            if not captioner_mode:    
                for i in range(len(sents)):
                    store_dict[f'generated_captions_{task}'].append({'video_id':ids[i], 'caption': sents[i]})
                
            else:
                for i in range(len(ids)):
                    store_dict[f'generated_captions_{task}'][ids[i]] = sents[i*generate_nums : (i+1)*generate_nums]
                if  len(store_dict[f'generated_captions_{task}']) > 20000:
                    rank= dist.get_rank()
                    json.dump(store_dict[f'generated_captions_{task}'],open(os.path.join(result_folder, f'gencap_rank{rank}_idx{gen_idx}_{task}.json'), 'w'))
                    gen_idx+=1
                    store_dict[f'generated_captions_{task}'] = {}
            pbar.update(1)
    
    if captioner_mode:
        for task in subtasks:
            if len(store_dict[f'generated_captions_{task}']) > 0:
                rank= dist.get_rank()
                json.dump(store_dict[f'generated_captions_{task}'],open(os.path.join(result_folder, f'gencap_rank{rank}_idx{gen_idx}_{task}.json'), 'w'))
                gen_idx+=1
        return val_log


    annfile_path = eval_loader.dataset.annfile
    pbar.close()

    for task in subtasks:
        results = [i for j in all_gather_list(store_dict[f'generated_captions_{task}'])  for i in j]
        if dist.get_rank()==0:
            val_log[f'cap_{task}'] = compute_metric_cap(results, annfile_path) 
            json.dump(results,open(os.path.join(result_folder, f'step_{global_step}_{task}.json'), 'w'))
    
    return val_log



@torch.no_grad()
def evaluate_ret(model, tasks, val_loader, global_step):
    val_log = {}
    ids = []
    ids_txt = []
    input_ids = []
    attention_mask = []
 
    subtasks = tasks.split('%')[1:]
    store_dict = {}
    feat_t = []
    feat_a = []
    feat_v = []
    feat_v_frames = []          # per-frame video, present only when dump_frame_feats is set
    feat_s = []
    feat_d = []

    for task in subtasks:
        # store_dict[f'feat_cond_{task}'] = []
        store_dict[f'condition_feats_{task}'] = []        

    for i, batch in tqdm(enumerate(val_loader), total=len(val_loader)):
        batch = edict(batch)
        evaluation_dict= model(batch, tasks, compute_loss=False)
        # evaluation_dict = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in evaluation_dict.items()}

        feat_t.append(evaluation_dict['feat_t'])
        feat_a.append(evaluation_dict['feat_a'])
        if 'feat_v' in evaluation_dict.keys():      # audio-only (AudioCaps T-A): no video
            feat_v.append(evaluation_dict['feat_v'])
        if 'feat_v_frames' in evaluation_dict.keys():
            feat_v_frames.append(evaluation_dict['feat_v_frames'])
        if 'feat_s' in evaluation_dict.keys():
            feat_s.append(evaluation_dict['feat_s'])
        if 'feat_d' in evaluation_dict.keys():
            feat_d.append(evaluation_dict['feat_d'])
      
        input_ids.append(evaluation_dict['input_ids'])
        attention_mask.append(evaluation_dict['attention_mask'])
        ids += batch.ids

        if 'ids_txt' in batch:
            if isinstance(batch['ids_txt'][0],list):
                ids_txt  +=  [j for i in batch.ids_txt for j in i]
            else:
                ids_txt  += batch.ids_txt
        else:    
            ids_txt  += batch.ids

  
        for task in subtasks:
            # store_dict[f'feat_cond_{task}'].append(evaluation_dict[f'feat_cond_{task}'])
            store_dict[f'condition_feats_{task}'].append(evaluation_dict[f'condition_feats_{task}'])
            # per-modality cross-encoder inputs, present only when the weighted reranker is on
            for key in evaluation_dict:
                if key.startswith(f'condition_feats_{task}_'):
                    store_dict.setdefault(key, []).append(evaluation_dict[key])

        
            
    ids = [j for i in all_gather_list(ids) for j in i]
    ids_txt = [j for i in all_gather_list(ids_txt) for j in i]
    check_test_items(val_loader, ids)
    input_ids = torch.cat([i for i in input_ids],dim=0)
    input_ids = ddp_allgather(input_ids)
    attention_mask = torch.cat([i for i in attention_mask],dim=0)
    attention_mask = ddp_allgather(attention_mask)
        
    feat_t = torch.cat(feat_t, dim = 0)
    feat_t = ddp_allgather(feat_t)

    feat_a = torch.cat(feat_a, dim = 0)
    feat_a = ddp_allgather(feat_a)

    if len(feat_v) > 0:        # audio-only (AudioCaps T-A): no video -> skip Gramian-volume/cosine-video block
        feat_v = torch.cat(feat_v, dim = 0)
        feat_v = ddp_allgather(feat_v)

        if len(feat_v_frames) > 0:
            feat_v_frames = ddp_allgather(torch.cat(feat_v_frames, dim=0))   # (N, F, d)

        if len(feat_s)>0:
            feat_s = torch.cat(feat_s, dim = 0)
            feat_s = ddp_allgather(feat_s)

        if len(feat_d)>0:
            feat_d = torch.cat(feat_d, dim = 0)
            feat_d = ddp_allgather(feat_d)
        # torch.save(feat_t,f"./experiments/{global_step}text_features_msrvtt.pt")
        # torch.save(feat_v,f"./experiments/{global_step}video_features_msrvtt.pt")
        # torch.save(feat_a,f"./experiments/{global_step}audio_features_msrvtt.pt")
        #torch.save(feat_s,f"./experiments/{global_step}subtitles_features_msrvtt.pt")
        # ---- The TASK STRING selects the volume's modalities (GRAM paper Table 1/4 protocol).
        # Before: the volume always used every modality the batch happened to carry, so
        # ret%tv / ret%tva / ret%tvas produced the SAME volume (measured: 39.6 for all three on
        # MSR-VTT) and only the ITM condition differed -- i.e. the "T-V" row was not text+video at
        # all. The paper is explicit that with two modalities "the volume computation degenerates
        # to the area of the triangle", so each row there is a different-arity volume.
        # volume_computation(language, *inputs) is GRAM's own arity-generic form (verified
        # numerically identical to volume_computation3/4/5, and it is the only one that can do the
        # 2-modality case); it ships in utils/volume.py but is never called anywhere in the repo.
        # A modality the task asks for but that is absent is a HARD ERROR: dropping it silently
        # would compute a lower-arity volume and still report it under the requested task name
        # (e.g. tvasd with no depth would quietly become tvas), which is exactly the failure above.
        # Everything below this point reports ONE result set, and the ITM block further down keys
        # store_dict by `task` -- the last subtask, leaked from the loop above. So with >1 subtask
        # the volume would come from subtasks[0] while the ITM re-rank used the last one: a silent
        # mismatch. Every config we run carries exactly one val subtask; fail loudly if that breaks
        # (with --first_eval true this fires in the first minutes, not after hours of training).
        assert len(subtasks) == 1, (
            f"val task has {len(subtasks)} subtasks {subtasks}: the volume would be built from "
            f"'{subtasks[0]}' but the ITM re-rank keyed on '{subtasks[-1]}'. Give the val config "
            f"one subtask (e.g. 'ret%tvas'), or run one eval per subtask.")
        _task = subtasks[0]
        _mods = _task[1:]                   # 'v' | 'va' | 'vas' | 'vasd' | 'a' ...
        _avail = {'v': feat_v, 'a': feat_a, 's': feat_s, 'd': feat_d}
        _feats = []
        for _m in 'vasd':
            if _m not in _mods:
                continue
            _f = _avail[_m]
            if not torch.is_tensor(_f) or _f.shape[0] == 0:
                raise RuntimeError(
                    f"task {_task} requires modality '{_m}' for the volume, but it is absent. "
                    f"Refusing to compute a {len(_feats)+1}-modal volume and label it {_task}.")
            _feats.append(_f)
        assert _feats, f"task {_task}: no non-text modality available for the volume"
        # per-clip missing-modality mask WITHIN this mode (mode-set _feats unchanged): a modality is
        # absent for clip j if its feature is a zero vector (the loader zero-fills a modality it could
        # not load). A missing modality is dropped from THAT clip's volume only (phantom-identity in
        # volume_computation_masked), so tva stays 3-modal where present but degrades to tv where audio
        # is gone. present=all-ones (every clip complete) == volume_computation byte-for-byte -> the
        # normal GRAM eval is unchanged. Same logic in train + eval + validation.
        _present = torch.stack([(f.norm(dim=-1) > 0.5).float() for f in _feats], dim=1)
        # score_mode selects the gallery geometry; 'volume' (default) is GRAM byte-for-byte.
        #   'centroid'           : SCA -- distance = 1 - cos(text, masked spherical mean)
        #   'volume_mean_imputed': GRAM-masked baseline (ii) -- missing vector mean-imputed
        #   'pmrl_raw'/'pmrl_norm': PMRL head -- distance = -lambda_1 (/|M| for norm)
        _score_mode = getattr(model.config, 'score_mode', 'volume')
        if _score_mode == 'centroid':
            from model.centroid import masked_spherical_mean, query_centroid_scores
            _z = torch.stack([f.float() for f in _feats], dim=1)
            _pres = _present
            # An arm trained with frame slots must be SCORED with frame slots: the video
            # enters as one slot per frame, weighted by the query. Evaluating such a
            # checkpoint through the pooled uniform centroid would measure a model that was
            # never trained, and would do it silently -- the shapes all still work.
            _frames = (torch.is_tensor(feat_v_frames) and feat_v_frames.shape[0] == _z.shape[0])
            if getattr(model.config, 'sca_frame_slots', False):
                if not _frames:
                    raise RuntimeError(
                        'sca_frame_slots is set but no per-frame video features reached the '
                        'scorer. Set model_cfg.dump_frame_feats=true in the eval config -- '
                        'scoring this checkpoint with the pooled centroid would report a '
                        'model that was never trained.')
                _vi = [m for m in 'vasd' if m in _mods].index('v')
                _zf = feat_v_frames.float()
                _zf = _zf / _zf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                _slots, _owner = [], []
                for _i in range(_z.shape[1]):
                    if _i == _vi:
                        _slots += [_zf[:, _f] for _f in range(_zf.shape[1])]
                        _owner += [_vi] * _zf.shape[1]
                    else:
                        _slots.append(_z[:, _i])
                        _owner.append(_i)
                _z = torch.stack(_slots, dim=1)
                _pres = _present[:, torch.tensor(_owner, device=_present.device)]
            if getattr(model.config, 'sca_query_weighting', False):
                _tau_w = float(getattr(model.config, 'sca_tau_w', 0.1))
                area = 1.0 - query_centroid_scores(feat_t.float(), _z, _pres, tau=_tau_w)
            else:
                _mu, _, _ = masked_spherical_mean(_z, _pres)
                area = 1.0 - feat_t.float() @ _mu.T
        elif _score_mode == 'volume_mean_imputed':
            from utils.volume import volume_computation_mean_imputed
            area = volume_computation_mean_imputed(feat_t, _feats, present=_present)
        elif _score_mode in ('pmrl_raw', 'pmrl_norm'):
            from model.pmrl_loss import pmrl_lambda1
            area = -pmrl_lambda1(feat_t.float(), [f.float() for f in _feats],
                                 present=_present, variant=_score_mode.split('_')[1])
        else:
            area = volume_computation_masked(feat_t, _feats, present=_present)
        LOGGER.info(f"[SCORE] task={_task} mode={_score_mode} over T+"
                    f"{''.join(m.upper() for m in 'vasd' if m in _mods)} = {len(_feats)+1}-modal")
        
        min_values_volume = torch.min(area, 1).values
        mean_values_volume = torch.mean(min_values_volume)
        val_log[f"gramian_value"] = {"value": mean_values_volume.item()}
    
    
        log = compute_metric_ret_area(area, ids, ids_txt, direction='forward')
        log = {k.replace('forward','volume_T2D'): v for k,v in log.items()}

        val_log[f'ret_area_forward'] = log

        log = compute_metric_ret_area(area.T, ids, ids_txt, direction='forward')
        log = {k.replace('backward','volume_D2T'): v for k,v in log.items()}

        val_log[f'ret_area_backard'] = log

        # video_similarity = feat_t @ feat_v.T

        # log = compute_metric_ret_area((area - video_similarity), ids, ids_txt, direction='backward')
        # log = {k.replace('backward','area_video'): v for k,v in log.items()}
        # val_log[f'ret_area_back_with_video'] = log
    

        # This rank's cross-encoder inputs are concatenated in host memory: at 32 frames on
        # ActivityNet the shard is ~31 GiB and concatenating it on the GPU ran out of memory;
        # one preallocated buffer, so host memory holds it once (4 ranks share 240 GB).
        # refine_score_matrix moves one clip's row back to the GPU when it reranks it, so the
        # values and their order are unchanged.
        store_dict[f'condition_feats_{task}'] = _concat_to_host(store_dict[f'condition_feats_{task}'])
        itm_rerank_num = model.config.itm_rerank_num
        #itm_rerank_num = 30

        # Query-weighted reranking: one extra cross-encoder pass per modality, combined by the
        # same w_m the centroid uses. gamma = 0 (default) skips all of it and the call below is
        # the one that produced every number we hold.
        _qw_kw = {}
        if float(getattr(model.config, 'sca_itm_qw_gamma', 0.0)) > 0:
            if _score_mode != 'centroid' or not getattr(model.config, 'sca_query_weighting', False):
                raise RuntimeError(
                    'sca_itm_qw_gamma is set but this config does not use the query-weighted '
                    'centroid (score_mode=%r, sca_query_weighting=%r). The reranker weights '
                    'would come from a rule the scorer never used.'
                    % (_score_mode, getattr(model.config, 'sca_query_weighting', False)))
            _mod_keys = [f'condition_feats_{task}_{m}' for m in task[1:]]
            _missing = [k for k in _mod_keys if k not in store_dict]
            if _missing:
                raise RuntimeError(
                    'per-modality condition_feats absent from the eval loop (%s). The weighted '
                    'reranker would silently reduce to the unweighted one.' % ', '.join(_missing))
            _per_mod = [torch.cat(store_dict[k], dim=0) for k in _mod_keys]
            # _z / _pres are the gallery slots the scorer weighted; the reranker must weigh the
            # SAME slots in the SAME order, which is why the modality letters drive both.
            _qw_kw = dict(per_modality=_per_mod, feat_t=feat_t, z=_z, present=_pres)
            LOGGER.info('[ITM-QW] gamma=%.2f tau_w=%.3f over %d modalities'
                        % (float(model.config.sca_itm_qw_gamma),
                           float(getattr(model.config, 'sca_tau_w', 0.1)), len(_per_mod)))

        itm_fwd = refine_score_matrix(store_dict[f'condition_feats_{task}'], input_ids, attention_mask, -area , model, itm_rerank_num, direction='forward', **_qw_kw)#-(area-video_similarity)
        log = compute_metric_ret(itm_fwd, ids, ids_txt, direction='forward')
        log = {k.replace('forward','volume_ITM_T2D'): v for k,v in log.items()}

        itm_bwd = refine_score_matrix(store_dict[f'condition_feats_{task}'], input_ids, attention_mask, -area, model, itm_rerank_num, direction='backward', **_qw_kw)
        log2 = compute_metric_ret(itm_bwd, ids, ids_txt, direction='backward')
        log2 = {k.replace('backward','volume_ITM_D2T'): v for k,v in log2.items()}
        log.update(log2)

        val_log[f'ret_itm_area'] = log

        # refine_score_matrix starts from zeros and writes the ITM probability into the top-k
        # cells only, so the reported metric is the cross-encoder's ranking alone -- the
        # aggregator score reaches it solely by choosing which k clips get scored. Dumping the
        # two matrices side by side lets that be quantified (recall@k of the candidate set) and
        # lets score fusion be evaluated post hoc, without re-running this ITM pass.
        _dump_rerank(task, area, itm_fwd, itm_bwd, ids, ids_txt, itm_rerank_num, global_step)

        # reranker swap: this model's cross-encoder reranks ANOTHER run's top-k candidates
        _ext = _external_candidates(task, ids, ids_txt, area)
        if _ext is not None:
            if _qw_kw:
                raise RuntimeError('SCA_EXTERNAL_CANDIDATES with sca_itm_qw_gamma > 0 is not supported')
            ext_fwd = refine_score_matrix(store_dict[f'condition_feats_{task}'], input_ids, attention_mask,
                                          _ext, model, itm_rerank_num, direction='forward')
            log = compute_metric_ret(ext_fwd, ids, ids_txt, direction='forward')
            val_log['ret_itm_ext'] = {k.replace('forward', 'volume_ITM_T2D'): v for k, v in log.items()}
            cand = compute_metric_ret(_ext, ids, ids_txt, direction='forward')
            val_log['ret_ext_candidates'] = {k.replace('forward', 'volume_T2D'): v for k, v in cand.items()}
            LOGGER.info(f"[EXT] own-candidates ITM T2D R@1 {val_log['ret_itm_area'].get('volume_ITM_T2D_r1')} | "
                        f"external-candidates ITM T2D R@1 {val_log['ret_itm_ext'].get('volume_ITM_T2D_r1')}")

    
        cosine_TV = torch.matmul(feat_t, feat_v.permute(1,0))
        cosine_TV = compute_metric_ret(cosine_TV, ids, ids_txt, direction='forward')
        val_log[f'cosine_TV'] = cosine_TV
    
        cosine_VT = torch.matmul(feat_v, feat_t.permute(1,0))
        cosine_VT = compute_metric_ret(cosine_VT, ids, ids_txt, direction='forward')
        val_log[f'cosine_VT'] = cosine_VT
    
        cosine_TA = torch.matmul(feat_t, feat_a.permute(1,0))
        cosine_TA = compute_metric_ret(cosine_TA, ids, ids_txt, direction='forward')
        val_log[f'cosine_TA'] = cosine_TA
    
        cosine_AT = torch.matmul(feat_a, feat_t.permute(1,0))
        cosine_AT = compute_metric_ret(cosine_AT, ids, ids_txt, direction='forward')
        val_log[f'cosine_AT'] = cosine_AT
    
    ## compute itc_score
    for task in subtasks:
        if  task == "tvas" or task == "tva" or task == "tvasd":
            continue
        #store_dict[f'feat_cond_{task}'] =  torch.cat(store_dict[f'feat_cond_{task}'], dim = 0)
        #store_dict[f'feat_cond_{task}'] = ddp_allgather(store_dict[f'feat_cond_{task}'])
        if task=='tv':
            score_matrix_t_cond = torch.matmul(feat_t, feat_v.permute(1,0))
        elif task=='ta':
            score_matrix_t_cond = torch.matmul(feat_t, feat_a.permute(1,0))
        store_dict[f'score_matrix_t_cond_{task}'] = score_matrix_t_cond
        log = compute_metric_ret(score_matrix_t_cond, ids, ids_txt, direction='forward')
        log = {k.replace('forward','video'): v for k,v in log.items()}
        if model.config.ret_bidirection_evaluation:
            log2 = compute_metric_ret(score_matrix_t_cond, ids, ids_txt, direction='backward')
            log2 = {k.replace('backward','txt'): v for k,v in log2.items()}
            log.update(log2)

        val_log[f'ret_itc_{task}'] = log


    #### compute itm_score
    for task in subtasks:
        if  task == "tvas" or task == "tva" or task == "tvasd":
            continue
        if task!="tvas" and task!="tva" and isinstance(store_dict[f'condition_feats_{task}'], list):
            store_dict[f'condition_feats_{task}'] = torch.cat(store_dict[f'condition_feats_{task}'],dim=0)
        itm_rerank_num = model.config.itm_rerank_num
        score_matrix = refine_score_matrix(store_dict[f'condition_feats_{task}'], input_ids, attention_mask, store_dict[f'score_matrix_t_cond_{task}'], model, itm_rerank_num, direction='forward')
        log = compute_metric_ret(score_matrix, ids, ids_txt, direction='forward')
        log = {k.replace('forward','video'): v for k,v in log.items()}

        if model.config.ret_bidirection_evaluation:
            score_matrix = refine_score_matrix(store_dict[f'condition_feats_{task}'], input_ids, attention_mask, store_dict[f'score_matrix_t_cond_{task}'], model, itm_rerank_num, direction='backward')
            log2 = compute_metric_ret(score_matrix, ids, ids_txt, direction='backward')
            log2 = {k.replace('backward','txt'): v for k,v in log2.items()}
            log.update(log2)

        val_log[f'ret_itm_{task}'] = log

    if dist.get_rank() == 0:
        wandb.log(val_log)
        
    return val_log

def check_test_items(val_loader, ids):
    """The clips this evaluation scored must be exactly the clips of the annotation file.

    The upstream loader (data/IndexAnno.py) replaces a clip it cannot read by a RANDOM other
    clip and only logs it. Such a run scores a duplicated clip in place of the real one, so
    the gallery is no longer the benchmark's. This check needs no log text: the gathered
    gallery ids must equal, as a multiset (benchmarks do repeat some ids), the ids of every
    annotation the dataset holds. Anything else stops the evaluation.
    """
    from collections import Counter
    from utils.hard_batches import dataset_ids
    dataset = getattr(getattr(val_loader, 'loader', val_loader), 'dataset', None)
    if dataset is None:
        raise RuntimeError('check_test_items: the evaluation loader exposes no dataset, so the '
                           'scored clips cannot be checked against the annotation file')
    want = Counter(dataset_ids(dataset, allow_duplicates=True))
    got = Counter(str(i) for i in ids)
    if got != want:
        extra = sorted((got - want).items())[:5]
        lost = sorted((want - got).items())[:5]
        raise RuntimeError('check_test_items: %s scored %d items but its annotation holds %d; '
                           'scored but not annotated (or too often): %s; annotated but not '
                           'scored: %s. The loader replaced or dropped test clips.'
                           % (getattr(dataset, 'name', '?'), sum(got.values()), sum(want.values()),
                              extra, lost))
    import hashlib
    digest = hashlib.sha256('\n'.join(sorted(got.elements())).encode()).hexdigest()[:16]
    LOGGER.info('[DATA] %s: %d test items scored, exactly the annotation file\'s %d (%d unique); ids sha256 %s'
                % (getattr(dataset, 'name', '?'), sum(got.values()), sum(want.values()), len(want), digest))


def _dump_rerank(task, area, itm_fwd, itm_bwd, ids, ids_txt, itm_rerank_num, global_step):
    """Save the dual-encoder and ITM score matrices so fusion can be studied post hoc.

    Off unless SCA_DUMP_RERANK names a directory, and then rank 0 only. Nothing about the
    reported metric changes -- this only records the two matrices that produced it.

    Why it is worth the disk: the reported number is the ITM ranking, and the aggregator
    influences it only by choosing the top-k candidate set. Whether a better aggregator can
    show up at all therefore depends on whether recall@k is saturated, which is measurable
    from exactly these two matrices and from nothing else in the log.
    """
    out_dir = os.environ.get('SCA_DUMP_RERANK', '')
    if not out_dir or dist.get_rank() != 0:
        return
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'rerank_{task}_step{global_step}.pt')
    torch.save({'task': task,
                # dual-encoder SCORE (higher = better), the same quantity refine_score_matrix
                # took the top-k of. area is a distance, hence the sign.
                'dual': (-area).float().cpu(),
                'itm_fwd': itm_fwd.float().cpu(),
                'itm_bwd': itm_bwd.float().cpu(),
                'ids': list(ids), 'ids_txt': list(ids_txt),
                'itm_rerank_num': int(itm_rerank_num),
                'global_step': int(global_step)}, path)
    LOGGER.info(f'[DUMP] rerank matrices -> {path}')


def _concat_to_host(chunks):
    """torch.cat(chunks) in host memory, holding the result once: each GPU chunk is copied into
    a preallocated buffer and released, so neither the GPU nor the host ever holds two copies."""
    rows = sum(c.shape[0] for c in chunks)
    out = torch.empty((rows,) + tuple(chunks[0].shape[1:]), dtype=chunks[0].dtype)
    at = 0
    while chunks:
        c = chunks.pop(0)
        out[at:at + c.shape[0]].copy_(c)
        at += c.shape[0]
        del c
    return out


def _external_candidates(task, ids, ids_txt, area):
    """Stage-1 score matrix of another run (SCA_EXTERNAL_CANDIDATES = its rerank dump), or None.

    The dump must come from the same annotation file, task and GPU count, so its rows and
    columns are this run's in the same order; anything else raises instead of re-aligning.
    """
    path = os.environ.get('SCA_EXTERNAL_CANDIDATES', '')
    if not path:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(f'SCA_EXTERNAL_CANDIDATES={path} does not exist')
    d = torch.load(path, map_location='cpu')
    if d.get('task') != task:
        raise RuntimeError(f"external candidates are for task {d.get('task')!r}, this eval is {task!r}")
    if list(d['ids']) != list(ids) or list(d['ids_txt']) != list(ids_txt):
        raise RuntimeError(
            'external candidate dump does not list the same gallery/queries in the same order '
            f"({len(d['ids'])}x{len(d['ids_txt'])} vs {len(ids)}x{len(ids_txt)}); run both evals "
            'with the same annotation file and the same GPU count')
    dual = d['dual'].to(device=area.device, dtype=torch.float32)
    if dual.shape != area.shape:
        raise RuntimeError(f'external score matrix {tuple(dual.shape)} != {tuple(area.shape)}')
    LOGGER.info(f'[EXT] reranking external candidates from {path}')
    return dual


def _qw_weights(model, feat_t_rows, z_clip, pres_clip):
    """Query-conditioned modality weights for ONE clip against a set of texts -> (N, L).

    The same w_m propto exp(<t, z_m>/tau_w) the centroid uses, so the reranker and the scorer
    weigh the modalities by the same rule rather than by two unrelated ones.
    """
    from model.centroid import query_weights
    n = feat_t_rows.shape[0]
    z = z_clip.unsqueeze(0).expand(n, -1, -1)                 # (N, L, d)
    pres = pres_clip.unsqueeze(0).expand(n, -1)               # (N, L)
    return query_weights(z, feat_t_rows, pres,
                         tau=float(getattr(model.config, 'sca_tau_w', 0.1)))


def refine_score_matrix(condition_feats, input_ids, attention_mask, score_matrix_t_cond, model,
                        itm_rerank_num, direction='forward',
                        per_modality=None, feat_t=None, z=None, present=None):
    """Rerank the top-k candidates with the cross-encoder.

    With `per_modality` (a list of single-modality condition_feats, in gallery order) the score
    becomes

        (1 - gamma) * ITM(joint)  +  gamma * sum_m w_m(t, clip) * ITM(modality m)

    gamma = 0 reproduces the current protocol exactly, including the same number of
    cross-encoder passes, so the flag degrades to the measured baseline rather than to
    something merely close to it.

    Why here. The reported metric is candidate recall times the reranker's accuracy on those
    candidates. The second factor is the small one -- 39.2% on AudioCaps against 89.9% recall --
    and SCA's query weighting reaches only the first. Each per-modality pass is exactly the
    input the tv / ta pretraining tasks give this cross-encoder, so no feature is rescaled and
    the frozen ITM head is never taken out of distribution; the weighting acts on the
    HEAD'S OUTPUTS, where it cannot break a calibration.
    """
    gamma = float(getattr(model.config, 'sca_itm_qw_gamma', 0.0)) if per_modality else 0.0
    if gamma > 0 and (feat_t is None or z is None or present is None):
        raise ValueError(
            'sca_itm_qw_gamma > 0 but the query weighting has no features to weigh with '
            '(feat_t/z/present missing). Refusing to fall back to the unweighted reranker '
            'under a config that claims to be weighting.')

    top_k = itm_rerank_num
    if direction=='forward':
        idxs = score_matrix_t_cond.topk(top_k,dim=1)[1]
    else:
        idxs = score_matrix_t_cond.topk(top_k,dim=0)[1]
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    nums = score_matrix_t_cond.shape[0]//world_size +1
    
    score_matrix_t_cond_new = torch.zeros_like(score_matrix_t_cond)
    idxs_new = torch.zeros_like(score_matrix_t_cond_new).long()
    if direction=='forward':
        for i in range(len(idxs)):
            for j in idxs[i]:
                idxs_new[i][j] = 1
    else:
        for i in range(idxs.shape[1]):
            for j in idxs[:,i]:
                idxs_new[j][i] = 1
    cur_length = condition_feats.shape[0]
    length_ls = all_gather_list(cur_length)
    start = 0
    start_ls = []
    end_ls = []
    for l in range(len(length_ls)):
        start_ls.append(start)
        end_ls.append(start+length_ls[l])
        start = start+length_ls[l]
    
    cur_score_matrix_t_cond = score_matrix_t_cond[:,start_ls[rank]:end_ls[rank]]
    cur_score_matrix_t_cond_new = score_matrix_t_cond_new[:,start_ls[rank]:end_ls[rank]]
    cur_idxs_new = idxs_new[:,start_ls[rank]:end_ls[rank]]

    if dist.get_rank() == 0:
        pbar = tqdm(total=cur_length)
    else:
        pbar = NoOp()
    for i in range(cur_length):
        if sum(cur_idxs_new[:,i] == 1) == 0:
            continue
        cur_scores = []
        cur_input_ids = input_ids[(cur_idxs_new[:,i] == 1)]
        cur_attention_mask = attention_mask[(cur_idxs_new[:,i] == 1)]
        

        cur_condition_feats = condition_feats[i].to(cur_input_ids.device).unsqueeze(0).expand(cur_input_ids.shape[0],-1,-1)
        total_len = len(cur_condition_feats)
        small_batch=25
        times = total_len//small_batch if total_len%small_batch==0 else total_len//small_batch+1

        for k in range(times):
            slice_input_ids = cur_input_ids[k*small_batch:(k+1)*small_batch]
            slice_attention_mask = cur_attention_mask[k*small_batch:(k+1)*small_batch]
            slice_condition_feats = cur_condition_feats[k*small_batch:(k+1)*small_batch]
            slice_scores = model.compute_slice_scores(slice_condition_feats, slice_input_ids, slice_attention_mask)
            cur_scores.append(slice_scores)
        cur_scores = torch.cat(cur_scores,dim=0)

        if gamma > 0:
            # One extra cross-encoder pass per modality over the same candidates. The weights
            # come from the texts actually being scored against THIS clip, so a caption about
            # a sound and a caption about a scene weigh the same clip's modalities differently.
            # condition_feats is this rank's SHARD, so i is local; z and present are the full
            # gallery and need the global row. Using i for both would weight each clip by
            # another clip's modality features on every rank but the first.
            gi = start_ls[rank] + i
            rows = torch.nonzero(cur_idxs_new[:, i] == 1, as_tuple=True)[0]
            w = _qw_weights(model, feat_t[rows].float(), z[gi].float(), present[gi].float())
            per_mod = []
            for cf_m in per_modality:
                mod_scores = []
                cur_cf_m = cf_m[i].unsqueeze(0).expand(cur_input_ids.shape[0], -1, -1)
                for kk in range(times):
                    mod_scores.append(model.compute_slice_scores(
                        cur_cf_m[kk*small_batch:(kk+1)*small_batch],
                        cur_input_ids[kk*small_batch:(kk+1)*small_batch],
                        cur_attention_mask[kk*small_batch:(kk+1)*small_batch]))
                per_mod.append(torch.cat(mod_scores, dim=0))
            stacked = torch.stack(per_mod, dim=1).to(w.dtype)          # (N, L)
            if stacked.shape[1] != w.shape[1]:
                raise ValueError(
                    'the reranker was given %d modality inputs but the query weights cover %d '
                    'slots -- the two disagree about what the modalities ARE, and pairing them '
                    'positionally would weight the wrong stream'
                    % (stacked.shape[1], w.shape[1]))
            cur_scores = ((1.0 - gamma) * cur_scores.to(w.dtype)
                          + gamma * (w * stacked).sum(dim=1)).to(cur_scores.dtype)

        cur_score_matrix_t_cond_new[:,i][(cur_idxs_new[:,i] == 1)] = cur_scores
        pbar.update(1)
    pbar.close()
    
    score_matrix_t_cond = ddp_allgather(cur_score_matrix_t_cond_new.T.contiguous()).T

    return score_matrix_t_cond






def compute_metric_ret(score_matrix, ids, ids_txt, direction='forward'):



    assert score_matrix.shape == (len(ids_txt),len(ids))

    if direction == 'forward': ### text-to-vision retrieval
        indice_matrix = score_matrix.sort(dim=-1,descending=True)[1].tolist()
        rank = []
        for i in range(len(ids_txt)):
            # gt_indice = ids.index(ids_txt[i][0])
            gt_indice = ids.index(ids_txt[i])
            rank.append(indice_matrix[i].index(gt_indice))
        
        rank = torch.tensor(rank).to(score_matrix)
        
        vr_r1 = (rank < 1).sum().item() / len(ids_txt)
        vr_r5 = (rank < 5).sum().item() / len(ids_txt)
        vr_r10 = (rank < 10).sum().item() / len(ids_txt)
        v_medianR = torch.median(rank).item() +1
        v_meanR = torch.mean(rank).item() +1
 
        eval_log = {'forward_r1': round(vr_r1*100,1),
                    'forward_recall': f'{round(vr_r1*100,1)}/{round(vr_r5*100,1)}/{round(vr_r10*100,1)}',
                    'forward_ravg': round((vr_r1 + vr_r5 + vr_r10)/3 *100,1)
                   }
   
    else: ### vision-to-text retrieval
       
        indice_matrix = score_matrix.sort(dim=0,descending=True)[1].permute(1,0).tolist()
        rank = []
        for i in range(len(ids)):
            gt_indices=[]
            for idx, id in enumerate(ids_txt):
                if id == ids[i]:
                    gt_indices.append(idx)

            rank.append(min([indice_matrix[i].index(idx) for idx in gt_indices]))
        
        rank = torch.tensor(rank).to(score_matrix)
        
        tr_r1 = (rank < 1).sum().item() / len(ids)
        tr_r5 = (rank < 5).sum().item() / len(ids)
        tr_r10 = (rank < 10).sum().item() / len(ids)
        t_medianR = torch.median(rank).item() +1
        t_meanR = torch.mean(rank).item() +1

        eval_log = {
                    'backward_r1': round(tr_r1*100,1),
                    'backward_recall': f'{round(tr_r1*100,1)}/{round(tr_r5*100,1)}/{round(tr_r10*100,1)}',
                    'backward_ravg': round((tr_r1 + tr_r5 + tr_r10)/3 *100,1)
                  }
    

    return eval_log


def compute_metric_ret_area(score_matrix, ids, ids_txt, direction='forward'):



    assert score_matrix.shape == (len(ids_txt),len(ids))

    if direction == 'forward': ### text-to-vision retrieval
        indice_matrix = score_matrix.sort(dim=-1,descending=False)[1].tolist()
        rank = []
        for i in range(len(ids_txt)):
            # gt_indice = ids.index(ids_txt[i][0])
            gt_indice = ids.index(ids_txt[i])
            rank.append(indice_matrix[i].index(gt_indice))
        
        rank = torch.tensor(rank).to(score_matrix)
        
        vr_r1 = (rank < 1).sum().item() / len(ids_txt)
        vr_r5 = (rank < 5).sum().item() / len(ids_txt)
        vr_r10 = (rank < 10).sum().item() / len(ids_txt)
        v_medianR = torch.median(rank).item() +1
        v_meanR = torch.mean(rank).item() +1
 
        eval_log = {'forward_r1': round(vr_r1*100,1),
                    'forward_recall': f'{round(vr_r1*100,1)}/{round(vr_r5*100,1)}/{round(vr_r10*100,1)}',
                    'forward_ravg': round((vr_r1 + vr_r5 + vr_r10)/3 *100,1)
                   }
   
    else: ### vision-to-text retrieval
       
        indice_matrix = score_matrix.sort(dim=0,descending=False)[1].permute(1,0).tolist()
        rank = []
        for i in range(len(ids)):
            gt_indices=[]
            for idx, id in enumerate(ids_txt):
                if id == ids[i]:
                    gt_indices.append(idx)

            rank.append(min([indice_matrix[i].index(idx) for idx in gt_indices]))
        
        rank = torch.tensor(rank).to(score_matrix)
        
        tr_r1 = (rank < 1).sum().item() / len(ids)
        tr_r5 = (rank < 5).sum().item() / len(ids)
        tr_r10 = (rank < 10).sum().item() / len(ids)
        t_medianR = torch.median(rank).item() +1
        t_meanR = torch.mean(rank).item() +1

        eval_log = {
                    'backward_r1': round(tr_r1*100,1),
                    'backward_recall': f'{round(tr_r1*100,1)}/{round(tr_r5*100,1)}/{round(tr_r10*100,1)}',
                    'backward_ravg': round((tr_r1 + tr_r5 + tr_r10)/3 *100,1)
                  }
    

    return eval_log




def compute_metric_cap(results, annfile_path, process=True):
    coco = COCO(annfile_path)
    cocoRes = coco.loadRes(results)
    cocoEval = COCOEvalCap(coco, cocoRes, process)
    cocoEval.evaluate()
    metric = cocoEval.eval
    metric = {k: round(v*100,2)  for k,v in metric.items()}
    return metric
