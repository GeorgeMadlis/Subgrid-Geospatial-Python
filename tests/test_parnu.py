import unittest
import numpy as np
from subgrid.parnu import fit_side

class KnownEdge(unittest.TestCase):
    def test_blurred_step_known_edge(self):
        import math
        x=np.arange(0.,101.,2.)
        y=np.array([500 + 2000 * .5 * (1 + math.erf((v-42)/(2**.5*8))) for v in x])
        fit, grad, flags=fit_side(x,y,8,300)
        self.assertLess(abs(fit-42),1)
        self.assertLess(abs(grad-42),2)
        self.assertNotIn('low_contrast',flags)

if __name__ == '__main__': unittest.main()
