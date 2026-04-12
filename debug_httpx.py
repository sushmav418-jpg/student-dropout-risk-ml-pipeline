import httpx
import inspect

print('httpx', httpx.__version__)
print(inspect.signature(httpx.Client.__init__))
