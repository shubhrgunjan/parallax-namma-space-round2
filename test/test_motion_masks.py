from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server.motion_masks import motion_outliers

class MotionMasksTest(unittest.TestCase):
    def setUp(self):
        self.F=np.array([[0,0,0],[0,0,-1],[0,1,0]],float)
    def test_static_parallax_is_kept(self):
        flow=np.zeros((20,30,2),np.float32);flow[...,0]=2
        self.assertFalse(motion_outliers(flow,-flow,self.F).any())
    def test_consistent_non_epipolar_motion_is_excluded(self):
        flow=np.zeros((20,30,2),np.float32);flow[...,1]=5
        self.assertTrue(motion_outliers(flow,-flow,self.F)[5,10])
    def test_uncertain_flow_and_pure_rotation_do_not_remove_static_structure(self):
        flow=np.zeros((20,30,2),np.float32);flow[...,1]=5
        self.assertFalse(motion_outliers(flow,np.zeros_like(flow),self.F).any())
        self.assertFalse(motion_outliers(flow,-flow,np.zeros((3,3))).any())
