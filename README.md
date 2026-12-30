# TailQ-MAPPO
## Evaluate the best checkpoint


python run/run_MAPPO.py --mode test --model_dir "./Best.pkl" --feature_normal 2 --od_edge_threshold 30 --env_seed 326 --test_iter 5 --test_seed 1314520 --report_tail_service_metrics --report_relocation_quota_metrics --tail_use_cvar true --tail_use_cost_critic true --tail_use_dual false --tail_fixed_penalty_beta 0.45 --tail_service_window 9 --tail_service_target 0.60 --tail_service_min_requests 5 --tail_service_cvar_alpha 0.90 --tail_service_budget 0.36 --tail_service_dual_lr 0.001 --tail_service_lambda_init 0.0 --tail_service_lambda_max 1.0 --use_relocation_quota_projection --relocation_quota_ratio 0.40 --use_risk_aware_quota_allocator --allow_i2_v2_sensitivity --dynamic_env
