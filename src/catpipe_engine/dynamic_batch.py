"""Dynamic model evaluation on fixed-cell CUDA solver slots."""
from itertools import islice
import numpy as np
import torch
from .engine import BatchedCalculator, Prediction
from .tensors import TensorBatch


class DynamicBatch(BatchedCalculator):
    def prepare_tensors(self,numbers,positions,cells,counts,pbc=True):
        layout = self._layout(numbers,cells,counts,pbc)
        pos = torch.as_tensor(positions,dtype=torch.float32,device=self.device).detach().clone().contiguous()
        if pos.shape!=(len(layout.numbers),3) or not torch.isfinite(pos).all():
            raise ValueError('Expected finite coordinates')
        return TensorBatch(layout,pos)

    def calculate_tensors(self,batch,positions=None):
        pos = batch.positions if positions is None else positions
        if batch._layout.engine is not self or pos.shape!=batch.positions.shape or pos.device!=batch.positions.device:
            raise ValueError('Incompatible dynamic batch')
        return self._predict(batch._layout,pos)

    def calculate(self,structure):
        return self.calculate_batch([structure])[0]

    def calculate_batch(self,structures,batch_size=None):
        size = self.batch_size if batch_size in (None,'auto') else batch_size
        if type(size)!=int or size<1:
            raise ValueError('Invalid batch size')
        result = []
        it = iter(structures)
        while frames:=list(islice(it,size)):
            batch = self.prepare_batch(frames)
            out = self.calculate_tensors(batch)
            if not torch.isfinite(out.energy).all() or not torch.isfinite(out.forces).all():
                raise FloatingPointError('Nonfinite dynamic output')
            result.extend(Prediction(e,f,None) for e,f in zip(out.energy.tolist(),
                          np.split(out.forces.cpu().numpy(),np.cumsum(batch.counts)[:-1])))
        return result

    def queue_predictor(self,batch,ids,coords,refill,with_stress):
        # The CUDA queue uses fixed-size slots. LBFGS refills as each task finishes.
        pool = batch._layout
        n = batch.counts[0]
        if min(batch.counts)!=max(batch.counts) or coords.shape!=(len(ids)*n,3):
            raise ValueError('dynamic queue requires equal-sized frames')
        selected = layout = None
        def predict():
            nonlocal selected,layout
            if selected is None or ((refill or with_stress) and len(ids)<len(batch.counts)):
                indices = [max(0,i) for i in ids.tolist()]
                if indices!=selected:
                    selected = indices
                    z = pool.numbers.reshape(-1,n)[indices].flatten()
                    layout = self._layout(z,pool.cells[indices],[n]*len(ids),pool.pbc[indices])
            out = self._predict(layout,coords)
            values = out.energy,out.forces
            return (*values,None) if with_stress else values
        predict.inputs = ()
        return predict
