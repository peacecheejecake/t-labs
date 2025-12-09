import torch

def torch_device(type=None):
  device = torch.device('cpu')
  
  if torch.cuda.is_available() or type == 'cuda':
    device = torch.device('cuda')
  elif torch.backends.mps.is_available() or type == 'mps':
    device = torch.device('mps')
    
  return device