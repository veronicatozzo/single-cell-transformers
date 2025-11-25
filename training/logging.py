## This is a separate file with all the wandb logic concentrated so that if we move to other logging systems (e.g. MLFlow) we only need to change these functions 
import wandb

def initialize_logs(args):
    if args.log == 'wandb':
        wandb.init(project='test_refactoring', settings=wandb.Settings(start_method='fork'))
        wandb.config.update(args)

def log_training_results(log, split, loss, acc, step, best=False):
    if log=='wandb':
        if best:
            wandb.run.summary[f"best_{split}_loss"]= loss
            wandb.run.summary[f"best_{split}_accuracy"]= acc
        else:
            wandb.log({f"{split}_loss": loss}, step=step)
            wandb.log({f"{split}_accuracy": acc}, step=step)
    

def log_evaluation_results(log, split, loss, acc):
    if log=='wandb':
        wandb.run.summary[f"EVAL_best_{split}_loss"] = loss
        wandb.run.summary[f"EVAL_best_{split}_accuracy"] = acc
#         wandb.log({"roc" : wandb.plot.roc_curve(y.cpu().detach().numpy(), 
#                                                     preds.cpu().detach().numpy(), 
#                                                     labels=None, classes_to_plot=None)})
#         wandb.log({"pr" : wandb.plots.precision_recall(y.cpu().detach().numpy(), 
#                                                            preds.cpu().detach().numpy(), 
#                                                            labels=None, classes_to_plot=None)})

def get_log_id(args):
    if args.log == 'wandb':
        return 'wandb_'+str(wandb.run.project)+'_'+str(wandb.run.id)
    else:
        return 'nolog'