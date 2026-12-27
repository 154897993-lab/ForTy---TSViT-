import socket,json,concurrent.futures
host='connect.westb.seetacloud.com'
ips=sorted({r[4][0] for r in socket.getaddrinfo(host,22291,type=socket.SOCK_STREAM)})
def probe(ip):
 try:
  c=socket.create_connection((ip,22291),timeout=4);c.close();return {'ip':ip,'tcp_open':True}
 except OSError as e:return {'ip':ip,'tcp_open':False,'error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:print(json.dumps(list(pool.map(probe,ips))))
