"""Lecteur pour fichiers NetCDF d'indices 1D (CDO). Requiert la bibliothèque C libnetcdf et numpy."""
import ctypes as C
from ctypes.util import find_library
import numpy as np
from pathlib import Path
_api=C.CDLL(find_library('netcdf') or 'libnetcdf.so')
_api.nc_strerror.restype=C.c_char_p
def check(rc):
    if rc!=0:
        raise RuntimeError(_api.nc_strerror(rc).decode('utf-8','replace'))
def get_attrs(ncid,v,n):
    attrs={}
    for i in range(n):
        name=C.create_string_buffer(257)
        check(_api.nc_inq_attname(ncid,v,i,name))
        length=C.c_size_t()
        typ=C.c_int()
        check(_api.nc_inq_att(ncid,v,name,C.byref(typ),C.byref(length)))
        if length.value>1000000:
            continue
        if typ.value==2:
            buf=C.create_string_buffer(length.value+1)
            check(_api.nc_get_att_text(ncid,v,name,buf))
            value=buf.value.decode('utf-8','replace')
        elif typ.value==12:
            continue
        elif length.value==1:
            val=C.c_double()
            check(_api.nc_get_att_double(ncid,v,name,C.byref(val)))
            value=val.value
        else:
            continue
        attrs[name.value.decode()]=value
    return attrs

def read_nc(path):
    """Renvoie {variable: array}, {variable: attributs} et attributs globaux. Limité aux petits fichiers."""
    nc=C.c_int()
    check(_api.nc_open(str(Path(path)).encode(),0,C.byref(nc)))
    try:
        nd,nv,na,un=[C.c_int() for _ in range(4)]
        check(_api.nc_inq(nc,C.byref(nd),C.byref(nv),C.byref(na),C.byref(un)))
        g=get_attrs(nc,-1,na.value)
        data,meta={},{}
        for v in range(nv.value):
            name=C.create_string_buffer(257)
            typ,n,att=C.c_int(),C.c_int(),C.c_int()
            dims=(C.c_int*1024)()
            check(_api.nc_inq_var(nc,v,name,C.byref(typ),C.byref(n),dims,C.byref(att)))
            size=[]
            for j in range(n.value):
                di=C.c_size_t()
                check(_api.nc_inq_dimlen(nc,dims[j],C.byref(di)))
                size.append(di.value)
            if np.prod(size)>1000000 or typ.value in (2,12):
                continue
            key=name.value.decode()
            info=get_attrs(nc,v,att.value)
            a=np.empty(tuple(size),dtype=np.float64)
            check(_api.nc_get_var_double(nc,v,a.ctypes.data_as(C.POINTER(C.c_double))))
            for k in ('_FillValue','missing_value'):
                if k in info:
                    a[a==info[k]]=np.nan
            a=a.squeeze()*info.get('scale_factor',1.0)+info.get('add_offset',0.0)
            data[key]=a
            meta[key]=info
        return data,meta,g
    finally:
        check(_api.nc_close(nc))
