"""Context-gated fallback and synchronous injectable tool adapter. No production endpoints."""
import re, threading
import v97, v98
# Narrow positive grammar; never override commerce, meta, negation or explicit state actions.
REF=r'(?:那件|这件|那条|这条|那款|这款|那个|这个|那双|这双|它)'
CAT=r'(?:'+ '|'.join(map(re.escape,sorted(v97.CAT,key=len,reverse=True)))+r'|衣服|服装|衣物|服饰)?'
FIELD=r'(?:颜色|色系|色调|主色|材质|面料|质地|领型|领口|袖长|袖口|版型|图案|花纹|纹理|腰部|下摆|提手|背带|肩带|装饰|饰件)'
FOLLOW=re.compile(r'^'+REF+CAT+r'(?:的'+FIELD+r'(?:(?:和|、)'+FIELD+r')*呢|是什么色(?:调|系)?|是什么颜色)[？?。！!]*$')
class Dispatcher(v98.Dispatcher):
 def handle(self,session,q,registry,fail=False):
  r=self.router.classify(q)
  if r['reason']!='low_margin' or r['baseline'] not in ('attribute','context') or not FOLLOW.fullmatch(q.strip()):
   return super().handle(session,q,registry,fail)
  st=self.sessions.setdefault(session,{'current':None,'previous':None})
  target,fields,reason=v98.resolve(q,registry,st,'context')
  # Explicit current binding required; never use unique-target default or jump to a different instance.
  if target is None or target!=st['current'] or not fields:
   return super().handle(session,q,registry,fail)
  self.calls.append((session,'attribute',target,fields))
  return dict(action='tool_error' if fail else 'attribute',target=target,fields=fields,reason='context_verified_low_margin',route='context',baseline=r['baseline'],margin=r['margin'])

class Adapter:
 """Inject handlers mapping attribute/knowledge/generate -> callable(payload).
 Handler must return matching envelope {ok: True, image_id, target_id, fields, data}.
 A failed or malformed reply never commits state; no retry or external rollback.
 """
 def __init__(self,router,handlers):
  self.router=router;self.handlers=dict(handlers);self.sessions={};self.registries={};self.lock=threading.RLock()
 def handle(self,request):
  with self.lock:return self._handle(request)
 def _handle(self,request):
  # Validate using V98's existing input contract without executing production tools.
  validator=v98.MockAPI(self.router)
  validator.handle(request)
  scope=(request['session_id'],request['image_id'])
  registry=request['instances']; signature=tuple(sorted((x['id'],x['category'],x['position']) for x in registry))
  if scope in self.registries and self.registries[scope]!=signature:raise ValueError('registry changed without new image revision')
  self.registries[scope]=signature
  prior=self.sessions.get(scope,{'current':None,'previous':None}).copy()
  d=Dispatcher(self.router);d.sessions[scope]=prior.copy()
  result=d.handle(scope,request['query'],registry);state=d.sessions[scope].copy();data=None;attempted=0
  payload=None
  if d.calls:
   _,tool,target,fields=d.calls[0]
   payload=dict(session_id=scope[0],image_id=scope[1],target_id=target,fields=fields,query=request['query'])
   try:
    handler=self.handlers.get(tool)
    if handler is None:raise RuntimeError('missing_handler')
    attempted=1; reply=handler(payload.copy() | {'fields':fields.copy()})
    if not isinstance(reply,dict) or reply.get('ok') is not True or any(k not in reply or reply[k]!=payload[k] for k in ('image_id','target_id','fields')) or 'data' not in reply or reply['data'] is None:raise ValueError('invalid_tool_response')
    data=reply['data']
   except Exception as exc:
    state=prior;result=dict(result,action='tool_error',reason='adapter_'+type(exc).__name__)
  self.sessions[scope]=state
  return dict(result=result,state=state.copy(),payload=payload,handler_attempts=attempted,data=data)
