"""Exercise the geometry of the training matrices on synthetic signed distances."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq194_loss import METHODS, REG, arrange, matrix, solve


class Projection(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.y = torch.tensor([[1.,-2.,3.],[-1.,-1.,1.],[0.,1.,-1.],[0.,0.,0.]],dtype=torch.float64)
        self.i = torch.eye(3,dtype=torch.float64)

    def test_trace_and_definiteness(self):
        for k in METHODS:
            a = matrix(torch,self.y,k)
            torch.testing.assert_close(a,a.mT)
            torch.testing.assert_close(a.diagonal(dim1=1,dim2=2).sum(1),a.new_full((4,),3.))
            self.assertGreaterEqual(torch.linalg.eigvalsh(a).min().item(),.6-1e-12)

    def test_collinear_and_reversed(self):
        y = self.y
        for k,q in (("G",.6),("T",.6),("R",1.5)):
            a = matrix(torch,y,k)
            for z in (y,-y,2*y):
                torch.testing.assert_close((a@z[:,:,None]).squeeze(-1),q*z)

    def test_orthogonal(self):
        w = self.y.new_tensor([2.,1.,0.])
        for k,q in (("G",1.2),("R",.75)):
            torch.testing.assert_close(matrix(torch,self.y,k)[0]@w,q*w)

    def test_scaled_sign_and_degenerate(self):
        for k in METHODS:
            a = matrix(torch,self.y,k)
            torch.testing.assert_close(a[-1],self.i)
            torch.testing.assert_close(a,matrix(torch,-7.*self.y,k))

    def test_diagonal_and_equal_magnitude(self):
        a = matrix(torch,self.y,"D")
        g = matrix(torch,self.y,"G")
        torch.testing.assert_close(a,torch.diag_embed(g.diagonal(dim1=1,dim2=2)))
        torch.testing.assert_close(a[1],self.i)
        torch.testing.assert_close(matrix(torch,self.y,"S")[1],g[1])
        self.assertFalse(torch.allclose(g[0],matrix(torch,self.y,"S")[0]))

    def test_permutation(self):
        j = [2,0,1]
        for k in METHODS:
            a = matrix(torch,self.y,k)
            torch.testing.assert_close(matrix(torch,self.y[:,j],k),a[:,j][:,:,j])

    def test_invalid_projection(self):
        for z in (self.y[:,1:],self.y*float("nan")):
            with self.assertRaises(ValueError):
                matrix(torch,z,"G")
        with self.assertRaises(ValueError):
            matrix(torch,self.y,"unknown")
