"""Compare the exact adapter tensors and observation files before a reader timeout."""
from shop_world import sha,ROOT
for i in range(4):
    ds=[ROOT/'runs'/f'view319_7B_binary_300_319_e2_{job}'for job in ['7802957','7803542']]
    for f in (f'adapter{i}/adapter_model.safetensors',f'arrive{i}.npy',f'cal{i}.npy',f'again{i}.npy'):
        if (ds[0]/f).exists():
            a,b=[sha(d/f)for d in ds]
            print(f,a,b,a==b)
