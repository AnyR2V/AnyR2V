"""Initialize the moving average from the pretrained weights on a fresh training run."""

from cosmos_transfer2._src.imaginaire.utils.callback import Callback
from cosmos_transfer2._src.imaginaire.utils import distributed, log


class StartEMA(Callback):
    def on_train_start(self, model, iteration=0):
        if iteration == 0 and model.config.ema.enabled:
            model.net_ema_worker.copy_to(src_model=model.net, tgt_model=model.net_ema)


class TrainingProgress(Callback):
    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration=0):
        if distributed.is_rank0() and iteration % self.config.trainer.logging_iter == 0:
            log.info(f"Step {iteration} | training loss {loss.detach().item():.6f}")
