import { test } from 'node:test';
import assert from 'node:assert/strict';
import { renderConnection } from '../engine/render-connection.js';
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
class Socket {
  static latest;
  constructor() { this.readyState=1; Socket.latest=this; this.sent=[]; }
  send(data) { this.sent.push(JSON.parse(data)); }
  close() { this.readyState=3; this.onclose?.(); }
}
test('one frame in flight; a decoded frame releases backpressure',async()=>{
 let frames=0;
 const connection=renderConnection({url:'wss://test',Socket,onFrame:async()=>frames++,onFailure:()=>assert.fail(),timeout:2000});
 assert.equal(connection.send({w:100}),true);assert.equal(connection.send({w:100}),false);
 await Socket.latest.onmessage({data:'frame'});assert.equal(frames,1);assert.equal(connection.send({w:100}),true);connection.dispose();
});
test('connection timeout switches away exactly once',async()=>{
 let failures=0;
 const connection=renderConnection({url:'wss://test',Socket,onFrame:async()=>{},onFailure:()=>failures++,timeout:25});
 await delay(60);Socket.latest.onerror();assert.equal(failures,1);assert.equal(connection.send({}),false);connection.dispose();
});
test('an established connection cannot wait forever for its next frame',async()=>{
 let failures=0;
 const connection=renderConnection({url:'wss://test',Socket,onFrame:async()=>{},onFailure:()=>failures++,timeout:50});
 await Socket.latest.onmessage({data:'first'});await delay(70);assert.equal(failures,0);
 connection.send({m:[]});await delay(80);assert.equal(failures,1);
});
test('disconnect and corrupt frames trigger fallback; late frames are ignored',async()=>{
 let failures=0,frames=0;
 const connection=renderConnection({url:'wss://test',Socket,onFrame:async()=>{frames++;throw Error('decode');},onFailure:()=>failures++,timeout:1000});
 await Socket.latest.onmessage({data:'bad'});await Socket.latest.onmessage({data:'late'});assert.equal(failures,1);assert.equal(frames,1);connection.dispose();
});
test('a constructor error switches away without hanging',()=>{
 let failures=0;class Broken { constructor(){throw Error('blocked');} }
 renderConnection({url:'bad',Socket:Broken,onFrame:async()=>{},onFailure:()=>failures++});assert.equal(failures,1);
});
