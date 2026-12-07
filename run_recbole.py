"""Run a CF backbone with the initialization strategies described in LLMPRO."""

import argparse

from recbole.quick_start import run_recbole, run_recboles


def resolve_model(backbone, initialization):
    """Keep paper backbone names in commands and legacy class names in checkpoints."""
    initialization_models = {
        "LightGCN": "ContGCN",
        "SGL": "ContSGL",
        "SGCL": "ContSGCL",
    }
    if initialization in {"llmpro", "rand", "uni", "var"}:
        return initialization_models.get(backbone, backbone)
    return backbone


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", type=str, default="BPR", help="name of models")
    parser.add_argument("--dataset", "-d", type=str, default="ml-100k", help="name of datasets")
    parser.add_argument('--gpu', '-g', type=str, default='0', help='gpu id')
    parser.add_argument('--lr', '-l', type=float, default=0.001, help='learing rate')
    parser.add_argument('--weight_decay', '-w', type=float, default=0.0, help='weight decay')
    parser.add_argument('--tem', '-t', type=float, default=None, help='temporary parameters')
    parser.add_argument('--opt', '-o', choices=('llmpro', 'rand', 'uni', 'var'), default=None, help='initialization strategy; omit for the original backbone')
    parser.add_argument('--ae_epochs', type=int, default=None, help='pre-training epochs for LLMPRO autoencoder')
    parser.add_argument('--ae_lr', type=float, default=None, help='learning rate for LLMPRO autoencoder pre-training')
    parser.add_argument('--ae_batch_size', type=int, default=None, help='mini-batch size for LLMPRO pre-training')
    parser.add_argument('--ae_tail_power', type=float, default=None, help='inverse-degree power p for LLMPRO (default 0.5)')
    parser.add_argument('--ae_uniform_weight', type=float, default=None, help='weight for uniformity loss (default 1.0)')
    parser.add_argument('--ae_l2_reg', type=float, default=None, help='L2 regularization on item bottleneck norms (default 0)')
    parser.add_argument('--ae_weight_decay', type=float, default=None, help='Adam weight decay on AE parameters (main-experiment default: 0.0)')
    parser.add_argument('--ae_embedding_cache_dir', type=str, default=None, help='directory to cache/save init embeddings (e.g. init_embedding)')
    parser.add_argument('--emb_init', type=str, default=None, help='item feature field used as pretrained embedding (default: llm_embedding from dataset yaml); also overrides load_col for item')
    parser.add_argument('--eval_step', type=int, default=None, help='evaluation step (default: 1)')
    parser.add_argument('--stopping_step', type=int, default=None, help='early stopping patience (default: 10)')
    parser.add_argument('--valid_metric', type=str, default=None, help='early stopping metric (e.g. Recall@10, NDCG@10)')
    parser.add_argument('--repeatable', type=lambda x: x.lower() == 'true', default=None, help='whether to allow repeat recommendations (paper setting: false)')
    parser.add_argument('--seed', type=int, default=None, help='random seed (overrides config default)')
    parser.add_argument('--suffix', '-s', type=str, default=None, help='suffix logger')
    parser.add_argument("--config_files", type=str, default=None, help="config files")
    parser.add_argument("--run", '-r', type=str, default=None, help="config files")
    parser.add_argument(
        "--nproc", type=int, default=1, help="the number of process in this group"
    )
    parser.add_argument(
        "--ip", type=str, default="localhost", help="the ip of master node"
    )
    parser.add_argument(
        "--port", type=str, default="5678", help="the port of master node"
    )
    parser.add_argument(
        "--world_size", type=int, default=-1, help="total number of jobs"
    )
    parser.add_argument(
        "--group_offset",
        type=int,
        default=0,
        help="the global rank offset of this group",
    )

    args, extra_args = parser.parse_known_args()
    removed_options = {'--user_agg', '-u', '--ae_hidden_dims', '--ae_pca_init', '--ae_no_user_uniformity'}
    if any(arg.split('=', 1)[0] in removed_options for arg in extra_args):
        parser.error('LLMPRO uses mean user aggregation and an SVD-initialized linear autoencoder with both uniformity terms; the experimental switches have been removed.')
    model_name = resolve_model(args.model, args.opt)

    config_file_list = (
        args.config_files.strip().split(" ") if args.config_files else None
    )
    config_dict = {}
    if args.opt is not None:
        config_dict["emb_selection"] = args.opt
    if args.ae_epochs is not None:
        config_dict["ae_epochs"] = args.ae_epochs
    if args.ae_lr is not None:
        config_dict["ae_lr"] = args.ae_lr
    if args.ae_batch_size is not None:
        config_dict["ae_batch_size"] = args.ae_batch_size
    if args.ae_tail_power is not None:
        config_dict["ae_tail_power"] = args.ae_tail_power
    if args.ae_uniform_weight is not None:
        config_dict["ae_uniform_weight"] = args.ae_uniform_weight
    if args.ae_l2_reg is not None:
        config_dict["ae_l2_reg"] = args.ae_l2_reg
    if args.ae_weight_decay is not None:
        config_dict["ae_weight_decay"] = args.ae_weight_decay
    if args.ae_embedding_cache_dir is not None:
        config_dict["ae_embedding_cache_dir"] = args.ae_embedding_cache_dir
    if args.emb_init is not None:
        config_dict["emb_init"] = args.emb_init
        # Ensure the selected embedding column is actually loaded from the .item file
        config_dict["load_col"] = {
            "inter": ["user_id", "item_id", "rating", "timestamp"],
            "item": ["item_id", "description", args.emb_init],
        }
    if args.eval_step is not None:
        config_dict["eval_step"] = args.eval_step
    if args.stopping_step is not None:
        config_dict["stopping_step"] = args.stopping_step
    if args.valid_metric is not None:
        config_dict["valid_metric"] = args.valid_metric
    if args.seed is not None:
        config_dict["seed"] = args.seed
    if args.repeatable is not None:
        config_dict["repeatable"] = args.repeatable
    if args.tem is not None:
        config_dict["temperature"] = args.tem

    if args.nproc == 1 and args.world_size <= 0:
        run_recbole(
            args=args,
            model=model_name,
            dataset=args.dataset,
            config_file_list=config_file_list,
            config_dict=config_dict,
        )
    else:
        if args.world_size == -1:
            args.world_size = args.nproc
        import torch.multiprocessing as mp

        mp.spawn(
            run_recboles,
            args=(
                model_name,
                args.dataset,
                config_file_list,
                args.ip,
                args.port,
                args.world_size,
                args.nproc,
                args.group_offset,
            ),
            nprocs=args.nproc,
        )
