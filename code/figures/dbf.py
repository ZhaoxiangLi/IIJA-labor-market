import struct, pandas as pd
def read_dbf(path, cols=None):
    with open(path,'rb') as f:
        h=f.read(32); n=struct.unpack('<I',h[4:8])[0]; hl=struct.unpack('<H',h[8:10])[0]; rl=struct.unpack('<H',h[10:12])[0]
        fields=[]
        while True:
            fd=f.read(32)
            if fd[0]==0x0D: break
            fields.append((fd[:11].split(b'\x00')[0].decode(),fd[11:12].decode(),fd[16]))
        f.seek(hl); data=f.read(n*rl)
    rows=[]
    for i in range(n):
        rec=data[i*rl:(i+1)*rl]; pos=1; r={}
        for name,t,ln in fields:
            if cols is None or name in cols: r[name]=rec[pos:pos+ln].decode('latin1').strip()
            pos+=ln
        rows.append(r)
    return pd.DataFrame(rows)
