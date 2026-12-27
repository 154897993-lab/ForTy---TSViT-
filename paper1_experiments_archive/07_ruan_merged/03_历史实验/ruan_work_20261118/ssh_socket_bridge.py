"""SSH ProxyCommand using Python's normal TCP route; no credentials handled."""
import sys,socket,threading,os,time
conn=None
for attempt in range(3):
 try:conn=socket.create_connection((sys.argv[1],int(sys.argv[2])),timeout=5);break
 except OSError:
  if attempt==2:raise
  time.sleep(1)
conn.settimeout(None)
def forward_input():
 try:
  while True:
   data=os.read(0,65536)
   if not data:break
   conn.sendall(data)
 finally:
  try:conn.shutdown(socket.SHUT_WR)
  except OSError:pass
threading.Thread(target=forward_input,daemon=True).start()
while True:
 data=conn.recv(65536)
 if not data:break
 while data:
  sent=os.write(1,data);data=data[sent:]
conn.close()
