import torch
import numpy as np
import json
import os
import time
from pathlib import Path

import httpx
import pandas as pd
from alpha_knowledge.alpha_pool import AlphaKnowledgePool
from alphagen.data.expression_knowledge_graph import ExpressionKnowledgeGraph, ExpressionNode
from alphagen.data import expression as exp_module
from alphagen.data.tree import ExpressionParser
from alphagen_qlib.stock_data import StockData
from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr, batch_ret, batch_sharpe_ratio, batch_max_drawdown
from gan.utils.builder import exprs2tensor

from typing import List, Tuple, Optional, Set, Any
from openai import OpenAI, APIError
from utils.prompt import *
from tqdm import tqdm




def remove_linearly_dependent_rows(x, y, to_pred, tol=1e-10):
    """
    Remove linearly dependent rows using efficient rank detection for speed.
    
    Args:
        x: Training factor matrix (n_samples, n_factors)
        y: Target matrix (n_samples, n_targets)
        to_pred: Prediction factor matrix (n_stocks, n_factors)
        tol: Tolerance for linear independence
    
    Returns:
        x_filtered: Filtered training matrix
        y_filtered: Filtered target matrix  
        to_pred: Original prediction matrix (unchanged)
        selected_rows: List of selected row indices
    """
    if x.shape[0] <= x.shape[1]:
        # If we have fewer samples than features, keep all samples
        return x, y, to_pred, list(range(x.shape[0]))
    
    # For efficiency, only check for linear dependence if we have many more samples than features
    # This is the common case where linear dependence in rows matters
    sample_ratio = x.shape[0] / x.shape[1]
    
    if sample_ratio < 5:  # Not enough samples to worry about row dependence
        return x, y, to_pred, list(range(x.shape[0]))
    
    try:
        # Use SVD on transposed matrix to find rank efficiently
        U, S, Vh = torch.linalg.svd(x.T, full_matrices=False)
        
        # Effective rank based on singular values
        rank = torch.sum(S > tol * S[0]).item()
        
        if rank >= min(x.shape[0], x.shape[1]):
            # Matrix is full rank, no need to remove rows
            return x, y, to_pred, list(range(x.shape[0]))
        
        # If rank deficient, use QR decomposition to find independent rows
        Q, R = torch.linalg.qr(x.T, mode='reduced')
        diag_R = torch.diagonal(R, dim1=-2, dim2=-1)
        pivot_mask = torch.abs(diag_R) > tol
        
        if not torch.any(pivot_mask):
            selected_rows = [0]
        else:
            selected_rows = torch.where(pivot_mask)[0].tolist()
            if len(selected_rows) == 0:
                selected_rows = [0]
                
    except:
        # If SVD/QR fails, keep all rows
        return x, y, to_pred, list(range(x.shape[0]))
    
    # Filter matrices
    x_filtered = x[selected_rows]
    y_filtered = y[selected_rows] if y is not None else None
    
    return x_filtered, y_filtered, to_pred, selected_rows


def remove_linearly_dependent_cols(x, to_pred, tol=1e-10):
    """
    Remove linearly dependent columns (factors) using QR decomposition with pivoting for speed.
    
    Args:
        x: Training factor matrix (n_samples, n_factors)
        to_pred: Prediction factor matrix (n_stocks, n_factors)
        tol: Tolerance for linear independence
    
    Returns:
        x_filtered: Filtered training matrix
        to_pred_filtered: Filtered prediction matrix
        selected_factors: List of selected factor indices
    """
    if x.shape[1] <= 1:
        return x, to_pred, list(range(x.shape[1]))
    
    # Use SVD for more robust rank detection (faster than iterative QR)
    try:
        U, S, Vh = torch.linalg.svd(x, full_matrices=False)
        
        # Find columns corresponding to significant singular values
        rank = torch.sum(S > tol * S[0]).item()  # Relative tolerance
        
        if rank == 0:
            selected_factors = [0]
        else:
            # Use the first 'rank' columns as they correspond to largest singular values
            selected_factors = list(range(min(rank, x.shape[1])))
            
    except:
        # Fallback to QR decomposition if SVD fails
        Q, R = torch.linalg.qr(x, mode='reduced')
        diag_R = torch.diagonal(R, dim1=-2, dim2=-1)
        pivot_mask = torch.abs(diag_R) > tol
        
        if not torch.any(pivot_mask):
            selected_factors = [0]
        else:
            selected_factors = torch.where(pivot_mask)[0].tolist()
            if len(selected_factors) == 0:
                selected_factors = [0]
    
    # Filter matrices
    x_filtered = x[:, selected_factors]
    to_pred_filtered = to_pred[:, selected_factors]
    
    return x_filtered, to_pred_filtered, selected_factors


def calculate_vif(x):
    """
    Calculate Variance Inflation Factor for each feature.
    VIF > 10 indicates multicollinearity issues.
    """
    n_features = x.shape[1]
    vif_scores = torch.zeros(n_features)
    
    for i in range(n_features):
        # Regression of feature i on all other features
        y_i = x[:, i]
        x_others = torch.cat([x[:, :i], x[:, i+1:]], dim=1)
        
        if x_others.shape[1] == 0:
            vif_scores[i] = 1.0
            continue
            
        try:
            # Add constant term
            ones = torch.ones(x_others.shape[0], 1, device=x.device)
            x_others_const = torch.cat([x_others, ones], dim=1)
            
            # Solve regression
            coef = torch.linalg.lstsq(x_others_const, y_i.unsqueeze(1), rcond=1e-15).solution
            y_pred = x_others_const @ coef
            
            # Calculate R-squared
            ss_res = torch.sum((y_i.unsqueeze(1) - y_pred) ** 2)
            ss_tot = torch.sum((y_i - torch.mean(y_i)) ** 2)
            r_squared = 1 - ss_res / ss_tot
            
            # VIF = 1 / (1 - R^2)
            vif_scores[i] = 1.0 / (1.0 - torch.clamp(r_squared, max=0.999))
            
        except:
            vif_scores[i] = float('inf')
    
    return vif_scores


def remove_multicollinearity_vif(x, to_pred, vif_threshold=10.0):
    """
    Remove factors with high VIF to address multicollinearity.
    
    Args:
        x: Training factor matrix (n_samples, n_factors)
        to_pred: Prediction factor matrix (n_stocks, n_factors)
        vif_threshold: VIF threshold above which factors are removed
    
    Returns:
        x_filtered: Filtered training matrix
        to_pred_filtered: Filtered prediction matrix
        selected_factors: List of selected factor indices
    """
    if x.shape[1] <= 1:
        return x, to_pred, list(range(x.shape[1]))
    
    selected_factors = list(range(x.shape[1]))
    
    while len(selected_factors) > 1:
        # Calculate VIF for current factors
        x_current = x[:, selected_factors]
        vif_scores = calculate_vif(x_current)
        
        # Find factor with highest VIF
        max_vif_idx = torch.argmax(vif_scores)
        max_vif = vif_scores[max_vif_idx]
        
        # If max VIF is below threshold, stop
        if max_vif <= vif_threshold:
            break
            
        # Remove the factor with highest VIF
        selected_factors.pop(max_vif_idx.item())
    
    # Filter matrices
    x_filtered = x[:, selected_factors]
    to_pred_filtered = to_pred[:, selected_factors]
    
    return x_filtered, to_pred_filtered, selected_factors

def chunk_batch_spearmanr(x, y, chunk_size=60):
    n_days = len(x)
    spearmanr_list= []
    for i in range(0, n_days, chunk_size):
        spearmanr_list.append(batch_spearmanr(x[i:i+chunk_size], y[i:i+chunk_size]))
    spearmanr_list = torch.cat(spearmanr_list, dim=0)
    return spearmanr_list


def get_tensor_metrics(x, y, risk_free_rate=0.0, args: Any = None):
    # Ensure tensors are 2D (days, stocks)
    if x.dim() > 2: x = x.squeeze(-1)
    if y.dim() > 2: y = y.squeeze(-1)

    ic_s = batch_pearsonr(x, y)
    ric_s = chunk_batch_spearmanr(x, y, chunk_size=args.chunk_size)
    ret_s = batch_ret(x, y)

    ic_s = torch.nan_to_num(ic_s, nan=0.)
    ric_s = torch.nan_to_num(ric_s, nan=0.)
    ret_s = torch.nan_to_num(ret_s, nan=0.) / args.label_days
    ic_s_mean = ic_s.mean().item()
    ic_s_std = ic_s.std().item() if ic_s.std().item() > 1e-6 else 1.0
    ric_s_mean = ric_s.mean().item()
    ric_s_std = ric_s.std().item() if ric_s.std().item() > 1e-6 else 1.0
    ret_s_mean = (ret_s).mean().item()
    ret_s_std = (ret_s).std().item() if (ret_s).std().item() > 1e-6 else 1.0

    # Calculate Sharpe Ratio and Maximum Drawdown for ret series
    ret_sharpe = batch_sharpe_ratio(ret_s, risk_free_rate).item()
    ret_mdd = batch_max_drawdown(ret_s).item()

    result = dict(
        ic=ic_s_mean,
        ic_std=ic_s_std,
        icir=ic_s_mean / ic_s_std,
        ric=ric_s_mean,
        ric_std=ric_s_std,
        ricir=ric_s_mean / ric_s_std,
        ret=ret_s_mean * len(ret_s) / 3,
        ret_std=ret_s_std,
        retir=ret_s_mean / ret_s_std,
        ret_sharpe=ret_sharpe,
        ret_mdd=ret_mdd,
    )
    return result, ret_s

class AlphaKnowledgeLogger:
    def __init__(self, test_data: StockData, target: exp_module.Expression, log_dir: str, args: Any):
        self.test_data = test_data
        self.target = target
        self.log_dir = log_dir
        self.args = args
    
    def load_test_res(self, pool: AlphaKnowledgePool, file: Any) -> None:
        state = pool.state
        exprs = state.get('exprs', [])
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.args.cuda)
        if self.args.instruments == 'sp500':
            QLIB_PATH = 'PATH/TO/data/qlib_data/us_data_qlib'
        else:
            QLIB_PATH = 'PATH/TO/.qlib/qlib_data/cn_data'
        close = exp_module.Feature(exp_module.FeatureType.CLOSE)
        target = exp_module.Ref(close, - 20) / close - 1
        train_end_time = f'2020-12-31'
        valid_start_time = f'2021-01-01'
        valid_end_time = f'2022-06-30'
        test_start_time = f'2022-07-01'
        test_end_time = f'2025-06-30'
        data_all = StockData(instrument=self.args.instruments, start_time='2010-01-01', end_time=test_end_time, qlib_path=QLIB_PATH)
        data_valid = StockData(instrument=self.args.instruments, start_time=valid_start_time, end_time=valid_end_time, qlib_path=QLIB_PATH)
        data_test = StockData(instrument=self.args.instruments, start_time=test_start_time, end_time=test_end_time, qlib_path=QLIB_PATH)
        
        fct_tensor = exprs2tensor(exprs, data_all, normalize=True)
        tgt_tensor = exprs2tensor([target], data_all, normalize=False)

        # 3. Pre-calculate daily metrics for all factors
        ic_list, ric_list, ret_list = [], [], []
        print("Pre-calculating daily metrics for each factor...")
        for i in tqdm(range(fct_tensor.shape[-1])):
            factor_slice = fct_tensor[..., i]
            target_slice = tgt_tensor[..., 0]
            ic_s = batch_pearsonr(factor_slice, target_slice)
            ric_s = chunk_batch_spearmanr(factor_slice, target_slice, chunk_size=self.args.chunk_size)
            #ret_s = batch_ret(factor_slice, target_slice)
            ic_list.append(torch.nan_to_num(ic_s, nan=0.))
            ric_list.append(torch.nan_to_num(ric_s, nan=0.))
            #ret_list.append(torch.nan_to_num(ret_s, nan=0.))

        ic_s = torch.stack(ic_list, dim=-1)
        ric_s = torch.stack(ric_list, dim=-1)
        #ret_s = torch.stack(ret_list, dim=-1)
        torch.cuda.empty_cache()

        # 4. Main adaptive combination loop
        pred_list = []
        shift = self.args.label_days + 1  # To avoid lookahead bias
        
        valid_test_days = data_valid.n_days + data_test.n_days
        start_day = len(fct_tensor) - valid_test_days
        
        print("Starting adaptive combination process...")
        pbar = tqdm(range(start_day, len(fct_tensor)))
        for cur in pbar:
            # Define rolling window for evaluation
            # begin = 0 if not np.isfinite(self.args.window) else max(0, cur - self.args.window - shift)
            begin = 0
            # Slice metrics for the current window
            cur_ic = ic_s[begin:cur-shift]
            cur_ric = ric_s[begin:cur-shift]
            
            # Calculate performance metrics over the window
            ic_mean = cur_ic.mean(dim=0)
            ic_std = cur_ic.std(dim=0)
            ric_mean = cur_ric.mean(dim=0)
            ric_std = cur_ric.std(dim=0)

            icir = ic_mean / ic_std
            ricir = ric_mean / ric_std
            
            # Filter and select best factors
            metrics_df = pd.DataFrame({
                'ric': ric_mean.cpu().numpy(),
                'ricir': ricir.cpu().numpy()
            })
            good_factors = metrics_df[(metrics_df['ric'].abs() > self.args.threshold_ric) & (metrics_df['ricir'].abs() > self.args.threshold_ricir)]
            if len(good_factors) < 1:
                good_factors = metrics_df.reindex(metrics_df.ricir.abs().sort_values(ascending=False).index).iloc[:1]
            
            good_idx = good_factors.iloc[:self.args.n_factors].index.to_list()
            
            # Prepare data for linear regression
            x = fct_tensor[begin:cur-shift, :, good_idx]
            y = tgt_tensor[begin:cur-shift, :, :]
            to_pred = fct_tensor[cur, :, good_idx]
            y = y.reshape(-1, y.shape[-1])
            x = x.reshape(-1, x.shape[-1])
            
            # Filter out NaNs
            valid_mask = torch.isfinite(y)[:, 0]
            y = y[valid_mask]
            x = x[valid_mask]
            
            to_pred = torch.nan_to_num(to_pred, nan=0.)
            
            # Remove linearly dependent columns (factors) for speed
            x, to_pred, selected_factors = remove_linearly_dependent_cols(x, to_pred, tol=self.args.linear_dep_tol)
            
            # Remove linearly dependent rows (samples) for speed  
            x, y, to_pred, selected_rows = remove_linearly_dependent_rows(x, y, to_pred, tol=self.args.linear_dep_tol)
            
            # Add constant for intercept
            ones = torch.ones_like(x[..., 0:1])
            x = torch.cat([x, ones], dim=-1)
            ones_pred = torch.ones_like(to_pred[..., 0:1])
            to_pred = torch.cat([to_pred, ones_pred], dim=-1)
            
            # Train regression and predict with improved stability
            try:
                # Check condition number before solving
                coef = torch.linalg.lstsq(x, y).solution
                
                pred = to_pred @ coef
                
            except Exception as e:
                print(f"Warning: Regression failed with error {e}, using zero prediction")
                # Handle singular matrix case
                pred = torch.zeros_like(to_pred[:, 0:1])

            pred_list.append(pred[:, 0])
            
            # Update progress bar description with running IC
            if len(pred_list) > 1:
                running_preds = torch.stack(pred_list, dim=0)
                running_targets = tgt_tensor[start_day:cur+1, :, 0]
                running_ic = batch_pearsonr(running_preds, running_targets).mean().item()
                pbar.set_description(f"Running IC: {running_ic:.4f}, Factors selected: {len(good_idx)}")


        # 5. Evaluate and display results
        print("\n" + "="*50)
        print("Adaptive combination finished. Calculating final metrics...")
        
        all_pred = torch.stack(pred_list, dim=0)
        
        # Slice predictions and targets for validation and test sets
        pred_valid = all_pred[:data_valid.n_days]
        pred_test = all_pred[data_valid.n_days:]
        
        tgt_valid = tgt_tensor[start_day : start_day + data_valid.n_days, :, 0]
        tgt_test = tgt_tensor[start_day + data_valid.n_days :, :, 0]
        
        # Calculate metrics
        valid_results, _ = get_tensor_metrics(pred_valid.cuda(), tgt_valid.cuda(), 0, self.args)
        test_results, ret_s = get_tensor_metrics(pred_test.cuda(), tgt_test.cuda(), 0, self.args)
        ret_s = ret_s.cpu().numpy()
        # Format and print results
        results_df = pd.DataFrame([valid_results, test_results], index=['Validation', 'Test'])
        print("\n--- Final Performance Metrics ---")
        
        # Print with full precision and no truncation
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', None)
        print(results_df.round(4))
        
        # Also print in a more parseable format
        file.write("\n--- Parseable Format ---")
        file.write(f"{'Dataset':<12} {'IC':>8} {'IC_STD':>8} {'ICIR':>8} {'RIC':>8} {'RIC_STD':>8} {'RICIR':>8} {'RET':>8} {'RET_STD':>8} {'RETIR':>8} {'RET_SR':>8} {'RET_MDD':>8}\n")
        for index, row in results_df.iterrows():
            file.write(f"{index:<12} {row['ic']:>8.4f} {row['ic_std']:>8.4f} {row['icir']:>8.4f} {row['ric']:>8.4f} {row['ric_std']:>8.4f} {row['ricir']:>8.4f} {row['ret']:>8.4f} {row['ret_std']:>8.4f} {row['retir']:>8.4f} {row['ret_sharpe']:>8.4f} {row['ret_mdd']:>8.4f}")
        
        file.write("="*50)
    
    def log(self, pool: AlphaKnowledgePool, graph: ExpressionKnowledgeGraph, iteration: int):
        print(f"=== Logging at iteration {iteration} ===")
        pool_path = os.path.join(self.log_dir, f'pool_{iteration}.json')
        with open(pool_path, 'w') as f:
            json.dump(pool.to_dict(), f, indent=4)
        graph_path = Path(self.log_dir) / f'graph_{iteration}.json'
        graph_path.write_text(json.dumps([node.as_dict() for node in graph.iter_nodes()], indent=2))
        if self.test_data is None:
            return
        state = pool.state
        exprs = state.get('exprs', [])
        target_test = pool._normalize_by_day(self.target.evaluate(self.test_data))
        n = len(exprs)
        print('---------------------------------------------')
        for i in range(n):
            expr = state['exprs'][i]
            expr_str = str(expr)
            ic_ret = state['ics_ret'][i]

            # Calculate test IC metrics
            value_test = pool._normalize_by_day(expr.evaluate(self.test_data))
            pearson_corrs_test = batch_pearsonr(value_test, target_test)
            ic_test = pearson_corrs_test.mean().item()
            icir_test = ic_test / (pearson_corrs_test.std().item() + 1e-6)
            ic_test_abs = float(np.abs(ic_test))
            icir_test_abs = float(np.abs(icir_test))

            # Update node test metrics if available
            if i < len(pool.expr2node):
                node = pool.expr2node[i]
                if node is not None:
                    node.test_ic = ic_test_abs
                    node.test_icir = icir_test_abs

            print(f'> Alpha #{i}: ic={ic_ret:.4f}, test_ic={ic_test:.4f}, test_icir={icir_test:.4f}, expr={expr_str}')
        if pool.size > 0:
            print(f'>> Best single ic: {np.max(pool.single_ics[:pool.size]):.4f}')
        print('---------------------------------------------')
        with open(os.path.join(self.log_dir, f'res.txt'), 'a+') as f:
            self.load_test_res(pool, f)



    

class AlphaKnowledgeTrainer:
    def __init__(self, pool: AlphaKnowledgePool, initial_expressions: List[Tuple[str, str, str]], test_data:StockData, target:exp_module.Expression, args: Any):
        self.pool = pool
        self.test_data = test_data
        self.target = target
        self.parser = ExpressionParser()
        self.graph = ExpressionKnowledgeGraph(depth_limit = args.depth_limit, expression_size_limit=args.max_length)
        self.pool.attach_knowledge_graph(self.graph)
        for (expr, topic, explanation) in initial_expressions:
            ic, mutic, icir = self.pool.get_ic_icir_mutics(self.parser.parse_factor(expr.strip().replace('%d', '10')))

            expression_node = self.graph.build_expression_node(expr.strip(), topic, explanation, args.max_length, ic, icir)
            if expression_node is None:
                print(f"Initial expression {expr} is invalid, skipping.")
                continue
            res = self.pool.try_new_expr(self.parser.parse_factor(expr.replace('%d', '10')), topic, explanation, expression_node)
            if res:
                self.graph.insert(expression_node=expression_node, parent_node=None)
        self.model_name = os.getenv("ALPHAPROBE_MODEL") or os.getenv("OPENAI_MODEL_NAME")
        endpoint = os.getenv("OPENAI_BASE_URL")
        key = os.getenv("OPENAI_API_KEY")
        if not all((self.model_name, endpoint, key)):
            raise ValueError('Set ALPHAPROBE_MODEL, OPENAI_BASE_URL and OPENAI_API_KEY')
        if args.max_requests < 1 or args.max_response_tokens < 1:
            raise ValueError('Request and response token limits must be positive')
        self.request_count = 0
        self.candidates_evaluated = 0
        self.max_requests = args.max_requests
        self.cost_cny_upper = 0.0
        self.budget_exhausted = False
        self.stop_reason = None
        self.max_cost_cny = args.max_cost_cny
        if self.max_cost_cny is not None:
            from urllib.parse import urlsplit
            if self.max_cost_cny <= 0 or self.model_name != 'deepseek-flash' or urlsplit(endpoint).hostname != 'api.deepseek.com':
                raise ValueError('Cost cap requires positive CNY budget and the verified official Flash endpoint')
        model_name = self.model_name.replace('/', '_')
        log_dir = os.path.join(
        'data/knowledge_logs',
        f'pool_{args.pool_capacity}',
        f'kg_dag_and_bayesian_icir_and_mutl_new_no_decay_{model_name}_{args.generate_num}_{args.instruments}_{args.temp}_{args.depth_limit}_{args.max_length}_{args.ic_mut_threshold}_{args.pool_capacity}_{args.search_time}_{args.ic_threshold}_{args.use_res_correlation}_{args.use_semantic_similarity}_{args.use_edit_distance}_{args.separate_leaf_non_leaf}_{args.icir_decay_threshold}_{args.times_decay}_{args.depth_decay}')

        log_dir = args.output_dir or log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.request_log = Path(log_dir) / "requests.jsonl"
        self.request_log.write_text("")
        self.logger = AlphaKnowledgeLogger(test_data, target, log_dir, args)
        self.client = OpenAI(
            api_key=key, base_url=endpoint, max_retries=0, timeout=90,
            http_client=httpx.Client(follow_redirects=False, timeout=90),
        )

    def _generate(self, prompt, parent, args):
        prompt_bytes = len((PROMPT_HEAD + prompt).encode('utf-8'))
        # UTF-8 bytes plus message overhead is a conservative token upper bound.
        reserved_cost = ((prompt_bytes + 256) * 2.0 + args.max_response_tokens * 8.0) / 1_000_000
        if (prompt_bytes > args.max_prompt_bytes or
                (self.max_cost_cny is not None and self.cost_cny_upper + reserved_cost > self.max_cost_cny)):
            self.budget_exhausted = True
            self.stop_reason = 'prompt_limit' if prompt_bytes > args.max_prompt_bytes else 'cost_limit'
            print('Stopping before request: conservative cost or prompt bound reached', flush=True)
            return ()
        self.request_count += 1
        # If a failed request has no usage receipt, conservatively charge the reservation.
        self.cost_cny_upper += reserved_cost
        start = time.monotonic()
        record = {'attempt': self.request_count, 'model': self.model_name, 'parent': parent,
                  'temperature': args.temp, 'max_tokens': args.max_response_tokens,
                  'reserved_cost_cny': reserved_cost, 'cost_cap_cny': self.max_cost_cny,
                  'pricing_verified_current': False, 'actual_billed_cny': None, 'estimate_basis': 'historical reference token rates; not an invoice', 'pricing_source': 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/'}
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{'role':'system','content':PROMPT_HEAD}, {'role':'user','content':prompt}],
                temperature=args.temp, top_p=1, max_tokens=args.max_response_tokens,
            )
            choice = response.choices[0]
            record['usage'] = response.usage.model_dump() if response.usage else None
            record['response_model'] = response.model
            if response.usage is not None:
                billed_upper = (response.usage.prompt_tokens * 2.0 + response.usage.completion_tokens * 8.0) / 1_000_000
                record['cost_cny_upper'] = billed_upper
                self.cost_cny_upper += billed_upper - reserved_cost
            record['cumulative_cost_cny_upper'] = self.cost_cny_upper
            record['finish_reason'] = choice.finish_reason
            content = (choice.message.content or '').strip()
            if content.startswith('```'):
                content = content.partition('\n')[2].removesuffix('```').strip()
            payload = json.loads(content)
            expressions = payload['expressions_fixed']
            explanations = payload['explanations']
            if not all(isinstance(values, list) and len(values) == args.generate_num
                       and all(isinstance(value, str) for value in values)
                       for values in (expressions, explanations)):
                raise ValueError('Invalid candidate arrays')
            record['status'] = 'ok'
            record['expressions'] = expressions
            return zip(expressions, explanations)
        except APIError as exc:
            record['status'] = type(exc).__name__
            record['http_status'] = getattr(exc, 'status_code', None)
            raise RuntimeError(f"Model request failed: {record['status']} (HTTP {record['http_status']})") from None
        except (ValueError, KeyError, IndexError, TypeError):
            record['status'] = 'invalid_response'
            print('Model response did not match the formula JSON schema')
            return ()
        finally:
            record['seconds'] = round(time.monotonic() - start, 3)
            record['cumulative_cost_cny_upper'] = self.cost_cny_upper
            with self.request_log.open('a') as f:
                f.write(json.dumps(record) + '\n')

    def _train_one_iteration(self, step: int, args: Any):

        def build_traces(paths: List[ExpressionNode]) -> str:
            if len(paths) <= 1:
                return ""
            res = ""
            for i in range(len(paths)):
                res += f"Expression: {paths[i].payload.source} Explanation: {paths[i].description}"
                if i < len(paths) - 1:
                    res += " -> "
            # print(f"Built traces: {res} for expression {paths[0].payload.source}")
            return res
        
        nodes_to_optimize, exprs_to_optimize = self.pool.search()
        nodes_str = [node.payload.source for node in nodes_to_optimize]
        print(f"Step {step}: optimizing {len(nodes_to_optimize)} nodes: {nodes_str}")
        iter = 0
        for node, parent_expr in tqdm(zip(nodes_to_optimize, exprs_to_optimize), desc=f"optimizing step {step}"):
            if node is None:
                print(f"Node  not found in graph at iter {iter}.")
                iter += 1
                continue
            iter += 1
            paths = self.graph.path_to_root(node)
            traces = build_traces(paths)
            topic = node.topic
            generation_prompt = PROMPT_FEATURES_AND_OPERATORS + PROMPT_GENERARTION.format(topic=topic, expressions=node.payload.source, traces=traces, num =args.generate_num, explanations = node.description)
            if self.request_count >= self.max_requests or self.budget_exhausted:
                break
            candidates = self._generate(generation_prompt, node.payload.source, args)
            parent_ic, parent_icir, parent_mut = self.pool.get_ic_icir_mutics(expr=parent_expr)
            if parent_mut is None or not np.size(parent_mut):
                continue
            for raw_expr, explanation in candidates:
                if self.graph.search(raw_expr.strip()) is not None:
                    node = self.graph.search(raw_expr.strip())
                    expr = node.payload.expression
                    print(f"Expression {raw_expr} already exists in the graph, not inserting.")
                    ic, icir, _ = self.pool.get_ic_icir_mutics(expr)
                    mut_ic = self.pool.get_mutl_ic(expr=expr)
                    if ic is not None:
                        if np.abs(parent_icir) < np.abs(icir) and np.abs(ic) > args.ic_threshold:
                            print(f"Expression {str(expr)} has higher ICIR {icir:.4f} than parent ICir {parent_icir:.4f}, while {str(expr)} ic {ic:.4f}, parent IC {parent_ic:.4f}. Try to insert early generated expression.")
                            self.pool.try_new_expr(expr, node.topic, node.description, node)
                        elif (np.abs(parent_icir) >= np.abs(icir) and mut_ic is not None 
                              and np.abs(mut_ic) < args.ic_new_threshold 
                              and np.abs(ic) > args.ic_threshold 
                              and np.abs(icir) > np.abs(parent_icir) * args.icir_decay_threshold
                              and np.max(np.abs(mut_ic)) < np.max(np.abs(parent_mut))):
                            print(f"Expression {str(expr)} has sufficient lower MutIC {mut_ic:.4f}, with parent mutic {np.max(np.abs(parent_mut)):.4f}. Try to insert early generated expression.")
                            self.pool.try_new_expr(expr, node.topic, node.description, node)
                    continue
                expr_obj: Optional[exp_module.Expression] = None
                if raw_expr.__contains__("%d"):
                    used_windows = [5,10, 20, 30]
                    max_ic, max_windows = 0.0, 5
                    expr_obj = None
                    for w in used_windows:
                        expr_ = raw_expr.replace("%d", str(w))
                        try:
                            expr_obj = self.parser.parse_factor(expr_)
                            ic = self.pool.get_ic(expr_obj)
                        except (ValueError, exp_module.OutOfDataRangeError) as exc:
                            print(f"Expression {expr_} is invalid: {exc}")
                            ic = None
                        
                        if ic is not None and np.abs(ic) > max_ic:
                            max_ic = np.abs(ic)
                            max_windows = w
                    expr_ = raw_expr.replace("%d", str(max_windows))
                    try:
                        expr_obj = self.parser.parse_factor(expr_)
                    except (ValueError, exp_module.OutOfDataRangeError) as exc:
                        print(f"Expression {expr_} is invalid: {exc}")
                else:
                    try:
                        expr_obj = self.parser.parse_factor(raw_expr)
                        max_ic = self.pool.get_ic(expr_obj)
                    except (ValueError, exp_module.OutOfDataRangeError) as exc:
                        print(f"Expression {raw_expr} is invalid: {exc}")
                if expr_obj is not None:
                    try:
                        ic, icir, mut_ics = self.pool.get_ic_icir_mutics(expr_obj)
                    except exp_module.OutOfDataRangeError:
                        continue
                    self.candidates_evaluated += 1
                    if ic is None or icir is None or mut_ics is None or not np.isfinite([ic, icir]).all():
                        continue
                    expression_node = self.graph.build_expression_node(
                        raw_expr.strip(), topic, explanation, args.max_length,
                        np.abs(ic), np.abs(icir), resolved=expr_obj)
                    if expression_node is None:
                        print(f"Generated expression {raw_expr} is invalid, skipping.")
                        continue
                    if ic is not None and np.abs(ic) > args.ic_threshold and np.abs(icir) >np.abs(parent_icir):
                        res = self.pool.try_new_expr(expr_obj, topic, explanation, expression_node)
                        if res:
                            print(f"Inserted new expression {str(expr_obj)} with ICIR {icir:.4f} higher than parent ICIR {parent_icir:.4f}, while current ic {ic:.4f}, parent IC {parent_ic:.4f}.")
                            self.graph.insert(expression_node=expression_node, parent_node=node)
                    elif (ic is not None and 
                          np.max(np.abs(mut_ics)) < args.ic_new_threshold and 
                          np.abs(ic) > args.ic_threshold and
                          np.abs(icir) > np.abs(parent_icir) * args.icir_decay_threshold and
                          np.max(np.abs(mut_ics)) < np.max(np.abs(parent_mut))):
                        res = self.pool.try_new_expr(expr_obj, topic, explanation, expression_node)
                        if res:
                            print(f"Inserted new expression {str(expr_obj)} with sufficient lower MutIC {np.max(np.abs(mut_ics)):.4f} than parent expression mutic . Current ic {ic:.4f}, parent IC {parent_ic:.4f}. Current icir {icir:.4f}, parent ICIR {parent_icir:.4f}.")
                            self.graph.insert(expression_node=expression_node, parent_node=node)

    def _log_status(self, iteration: int, args: Any):
        self.logger.log(self.pool, self.graph, iteration)
    
    def train(self, args: Any):
        iter_times = args.search_time
        for it in range(iter_times):
            print(f"=== Iteration {it+1}/{iter_times} ===")
            self._train_one_iteration(step=it + 1, args=args)
            if (it + 1) % args.log_freq == 0 or it == iter_times - 1 or self.request_count >= self.max_requests:
                self._log_status(it + 1, args)
            if self.request_count >= self.max_requests or self.budget_exhausted:
                break
        summary = {'requests': self.request_count, 'candidates_evaluated': self.candidates_evaluated,
                   'accepted_children': sum(node.parent is not None for node in self.graph.iter_nodes()),
                   'pool_size': self.pool.size, 'cost_cny_upper': self.cost_cny_upper,
                   'cost_cap_cny': self.max_cost_cny, 'budget_exhausted': self.budget_exhausted,
                   'pricing_verified_current': False, 'actual_billed_cny': None,
                   'iterations_completed': it + 1,
                   'stop_reason': self.stop_reason or ('request_limit' if self.request_count >= self.max_requests else 'iterations')}
        (Path(self.logger.log_dir) / 'search.json').write_text(json.dumps(summary, indent=2) + '\n')
