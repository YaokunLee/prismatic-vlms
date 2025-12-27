查看当前用户

```
root@d5f771481c48:/# whoami
root
```



卸载某个库

python -m pip uninstall -y flash-attn

python -m pip install --no-build-isolation "flash-attn==2.5.9"

python -m pip install --upgrade
torchvision==0.19.1+cu121
torchaudio==2.4.1+cu121
--extra-index-url https://download.pytorch.org/whl/cu121


查看某个库的版本

python -m pip show transformers
