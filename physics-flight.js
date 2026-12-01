import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import * as RAPIER_MOD from '@dimforge/rapier3d-compat';

const RAPIER = RAPIER_MOD.default?.World ? RAPIER_MOD.default : RAPIER_MOD;

const TOKEN_CRYSTAL_COUNT = 72;
const MAX_ACTIVE_PROBES = 8;
const PROBE_LIFETIME_SEC = 7.5;
const PROBE_SPEED = 42.0;
const PROBE_RADIUS = 0.38;
const PROBE_TRAIL_POINTS = 30;
const CORE_SAFE_RADIUS = 6.8;

/**
 * Deterministic PRNG for reproducible orbital token crystal placement.
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function smootherstep(t) {
  const x = clamp(t, 0, 1);
  return x * x * x * (x * (x * 6 - 15) + 10);
}

/**
 * Computes a smooth camera pullback multiplier for narrow/portrait viewports
 * where Three.js's vertical-FOV PerspectiveCamera narrows horizontal FOV.
 * Returns exactly 1.0 when aspect >= 1.15 so desktop/landscape framing is unchanged.
 *
 * @param {THREE.PerspectiveCamera} camera
 * @returns {number}
 */
function portraitPullbackFactor(camera) {
  const aspect = camera?.aspect || 1.6;
  if (aspect >= 1.15) return 1.0;

  const vFovHalfRad = THREE.MathUtils.degToRad((camera?.fov || 48) * 0.5);
  const tanHalfV = Math.tan(vFovHalfRad);
  const tanHalfH = tanHalfV * Math.max(aspect, 0.28);
  const refTanHalfH = tanHalfV * 1.35;

  const aspectRatio = refTanHalfH / tanHalfH;
  const rawPullback = clamp(1.0 + (aspectRatio - 1.0) * 0.4, 1.0, 1.75);
  const blend = aspect <= 1.0 ? 1.0 : 1.0 - smootherstep((aspect - 1.0) / 0.15);
  return clamp(1.0 + (rawPullback - 1.0) * blend, 1.0, 1.75);
}

function isMobileViewport() {
  return typeof window !== 'undefined' && window.innerWidth <= 960;
}

/**
 * Creates the Rapier3D zero-gravity physics simulation and the cinematic
 * traveling spacecraft camera system.
 *
 * @param {object} params
 * @param {THREE.Scene} params.scene
 * @param {THREE.PerspectiveCamera} params.camera
 * @param {HTMLCanvasElement} params.canvas
 * @param {Map<string, object>} params.bubbleEntries
 * @param {Map<string, object>} params.flowEdgeEntries
 */
export async function createPhysicsAndFlight({
  scene,
  camera,
  canvas,
  bubbleEntries,
  flowEdgeEntries,
}) {
  /* ==========================================================================
     1. RAPIER3D WASM INITIALIZATION (with graceful kinematic fallback)
     ========================================================================== */
  let rapierReady = false;
  let world = null;

  try {
    await RAPIER.init();
    world = new RAPIER.World({ x: 0, y: 0, z: 0 });
    rapierReady = true;
  } catch (err) {
    console.warn('Rapier3D WASM unavailable, using kinematic fallback:', err);
  }

  /* ==========================================================================
     2. BUBBLE RIGID BODIES (Core fixed, outer layers spring-tethered)
     ========================================================================== */
  const bubblePhysics = new Map();
  let idxFallback = 0;

  bubbleEntries.forEach((entry, id) => {
    const posArr = entry.node?.pos || [0, 0, 0];
    const radius = entry.node?.radius ?? 1.5;
    const isDynamic = entry.node?.dynamic !== false;
    const anchor =
      entry.anchor instanceof THREE.Vector3
        ? entry.anchor
        : new THREE.Vector3(posArr[0], posArr[1], posArr[2]);
    const seed = typeof entry.seed === 'number' ? entry.seed : idxFallback * 1.37;
    idxFallback += 1;

    let body = null;
    if (rapierReady && world) {
      const rbDesc = isDynamic
        ? RAPIER.RigidBodyDesc.dynamic()
            .setTranslation(anchor.x, anchor.y, anchor.z)
            .setLinearDamping(2.2)
            .setAngularDamping(1.8)
        : RAPIER.RigidBodyDesc.fixed().setTranslation(anchor.x, anchor.y, anchor.z);

      body = world.createRigidBody(rbDesc);
      const colDesc = RAPIER.ColliderDesc.ball(radius * 1.04)
        .setRestitution(0.75)
        .setDensity(id === 'mcp' ? 1.5 : 1.0);
      world.createCollider(colDesc, body);
    }

    bubblePhysics.set(id, {
      entry,
      body,
      anchor,
      seed,
      isDynamic,
      radius,
      // Kinematic fallback spring state
      fallbackOffset: new THREE.Vector3(),
      fallbackVel: new THREE.Vector3(),
    });
  });

  /* ==========================================================================
     3. 72 PHYSICAL ZERO-G TOKEN CRYSTALS (InstancedMesh)
     ========================================================================== */
  const tokenGeo = new THREE.OctahedronGeometry(0.2, 0);
  const tokenMat = new THREE.MeshStandardMaterial({
    color: 0xe0f2fe,
    emissive: 0x2563eb,
    emissiveIntensity: 0.85,
    roughness: 0.18,
    metalness: 0.65,
    flatShading: true,
  });
  const tokenMesh = new THREE.InstancedMesh(tokenGeo, tokenMat, TOKEN_CRYSTAL_COUNT);
  tokenMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  tokenMesh.frustumCulled = false;
  scene.add(tokenMesh);

  const tokenPalette = [0x38bdf8, 0x60a5fa, 0x34d399, 0xa78bfa, 0xfbbf24].map(
    (c) => new THREE.Color(c),
  );
  const tRand = mulberry32(202611);
  const tokenBodies = [];

  for (let i = 0; i < TOKEN_CRYSTAL_COUNT; i++) {
    const r = 6.5 + tRand() * 18.0;
    const angle = tRand() * Math.PI * 2;
    const y = -7.0 + tRand() * 15.0;
    const x = Math.cos(angle) * r;
    const z = Math.sin(angle) * r;
    const scale = 0.82 + tRand() * 0.58;
    const initOrbitalSpeed = 1.25;

    tokenMesh.setColorAt(i, tokenPalette[i % tokenPalette.length]);

    if (rapierReady && world) {
      const rb = world.createRigidBody(
        RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(x, y, z)
          .setLinearDamping(0.55)
          .setAngularDamping(0.45),
      );
      world.createCollider(
        RAPIER.ColliderDesc.ball(0.22 * scale).setRestitution(0.84).setDensity(0.24),
        rb,
      );
      rb.setLinvel(
        {
          x: -Math.sin(angle) * initOrbitalSpeed,
          y: (tRand() - 0.5) * 0.5,
          z: Math.cos(angle) * initOrbitalSpeed,
        },
        true,
      );
      rb.setAngvel(
        {
          x: (tRand() - 0.5) * 1.8,
          y: (tRand() - 0.5) * 1.8,
          z: (tRand() - 0.5) * 1.8,
        },
        true,
      );
      tokenBodies.push({
        rb,
        scale,
        pos: new THREE.Vector3(x, y, z),
        vel: new THREE.Vector3(
          -Math.sin(angle) * initOrbitalSpeed,
          0,
          Math.cos(angle) * initOrbitalSpeed,
        ),
        angle,
        radius: r,
        baseY: y,
        spinOffset: tRand() * Math.PI * 2,
      });
    } else {
      tokenBodies.push({
        rb: null,
        scale,
        pos: new THREE.Vector3(x, y, z),
        vel: new THREE.Vector3(
          -Math.sin(angle) * initOrbitalSpeed,
          0,
          Math.cos(angle) * initOrbitalSpeed,
        ),
        angle,
        radius: r,
        baseY: y,
        spinOffset: tRand() * Math.PI * 2,
      });
    }
  }
  if (tokenMesh.instanceColor) tokenMesh.instanceColor.needsUpdate = true;

  /* ==========================================================================
     4. INTERACTIVE KINETIC PROBES & EXPANDING SHOCKWAVE RINGS
     ========================================================================== */
  const probeGroup = new THREE.Group();
  scene.add(probeGroup);

  const probeCoreGeo = new THREE.SphereGeometry(PROBE_RADIUS * 0.65, 16, 12);
  const probeHaloGeo = new THREE.SphereGeometry(PROBE_RADIUS * 1.75, 16, 12);
  const activeProbes = [];
  let probePolarity = 0;

  function disposeProbe(probe) {
    if (rapierReady && world && probe.rb) {
      try {
        world.removeRigidBody(probe.rb);
      } catch {
        // Ignore if already removed
      }
    }
    probeGroup.remove(probe.mesh);
    probeGroup.remove(probe.trailLine);
    probe.coreMat.dispose();
    probe.haloMat.dispose();
    probe.trailGeo.dispose();
    probe.trailMat.dispose();
  }

  function triggerBubbleRipple(entry) {
    if (!entry?.shellUniforms?.uPulse) return;
    entry.shellUniforms.uPulse.value = 1.0;
  }

  /**
   * Fires a glowing high-velocity cyan/amber Rapier rigid-body probe sphere
   * forward from the camera's view direction into the constellation.
   */
  function launchProbe() {
    if (activeProbes.length >= MAX_ACTIVE_PROBES) {
      const oldest = activeProbes.shift();
      if (oldest) disposeProbe(oldest);
    }

    const isCyan = probePolarity % 2 === 0;
    probePolarity += 1;
    const colorHex = isCyan ? 0x38bdf8 : 0xf59e0b;
    const baseColor = new THREE.Color(colorHex);

    const forward = new THREE.Vector3();
    camera.getWorldDirection(forward).normalize();
    const spawnPos = camera.position
      .clone()
      .addScaledVector(forward, 2.4)
      .addScaledVector(camera.up, -0.38);

    const coreMat = new THREE.MeshBasicMaterial({
      color: isCyan ? 0xe0f2fe : 0xfef3c7,
      transparent: true,
      opacity: 1,
    });
    const haloMat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const mesh = new THREE.Mesh(probeCoreGeo, coreMat);
    const halo = new THREE.Mesh(probeHaloGeo, haloMat);
    mesh.add(halo);
    mesh.position.copy(spawnPos);
    probeGroup.add(mesh);

    // Fading ribbon-like line trail
    const trailPositions = new Float32Array(PROBE_TRAIL_POINTS * 3);
    const trailColors = new Float32Array(PROBE_TRAIL_POINTS * 3);
    for (let i = 0; i < PROBE_TRAIL_POINTS; i++) {
      trailPositions[i * 3] = spawnPos.x;
      trailPositions[i * 3 + 1] = spawnPos.y;
      trailPositions[i * 3 + 2] = spawnPos.z;
      const fade = 1 - i / (PROBE_TRAIL_POINTS - 1);
      trailColors[i * 3] = baseColor.r * fade;
      trailColors[i * 3 + 1] = baseColor.g * fade;
      trailColors[i * 3 + 2] = baseColor.b * fade;
    }
    const trailGeo = new THREE.BufferGeometry();
    trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3));
    trailGeo.setAttribute('color', new THREE.BufferAttribute(trailColors, 3));
    const trailMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const trailLine = new THREE.Line(trailGeo, trailMat);
    trailLine.frustumCulled = false;
    probeGroup.add(trailLine);

    const initialVel = forward.clone().multiplyScalar(PROBE_SPEED);
    let rb = null;
    if (rapierReady && world) {
      rb = world.createRigidBody(
        RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(spawnPos.x, spawnPos.y, spawnPos.z)
          .setLinvel(initialVel.x, initialVel.y, initialVel.z)
          .setLinearDamping(0.08)
          .setAngularDamping(0.2)
          .setCcdEnabled(true),
      );
      world.createCollider(
        RAPIER.ColliderDesc.ball(PROBE_RADIUS).setRestitution(0.92).setDensity(2.2),
        rb,
      );
    }

    activeProbes.push({
      rb,
      mesh,
      coreMat,
      haloMat,
      trailLine,
      trailGeo,
      trailMat,
      trailPositions,
      pos: spawnPos.clone(),
      vel: initialVel,
      age: 0,
      hitCooldowns: new Map(),
    });
  }

  // Visual expanding wave rings for triggerShockwave()
  const shockRings = [];
  const shockRingGeo = new THREE.RingGeometry(0.92, 1.0, 64);

  function spawnShockRing() {
    const mat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const ring = new THREE.Mesh(shockRingGeo, mat);
    ring.rotation.x = Math.PI / 2.25;
    scene.add(ring);
    shockRings.push({ mesh: ring, mat, age: 0, duration: 1.55 });
  }

  /* ==========================================================================
     5. STEP IMPULSES & GRAVITATIONAL SHOCKWAVE
     ========================================================================== */
  function applyStepImpulse(step) {
    if (!step || !Array.isArray(step.activeEdges)) return;

    step.activeEdges.forEach((eid) => {
      const edgeEntry = flowEdgeEntries.get(eid);
      const edge = edgeEntry?.edge;
      if (!edge) return;

      const src = bubblePhysics.get(edge.from);
      const dst = bubblePhysics.get(edge.to);
      if (!src || !dst) return;

      const dir = dst.entry.group.position
        .clone()
        .sub(src.entry.group.position);
      if (dir.lengthSq() > 1e-6) dir.normalize();
      else dir.set(0, 1, 0);

      const mag = edge.type === 'mcp' ? 5.2 : 3.2;

      if (dst.isDynamic) {
        if (rapierReady && dst.body) {
          dst.body.applyImpulse(
            { x: dir.x * mag, y: dir.y * mag, z: dir.z * mag },
            true,
          );
        } else {
          dst.fallbackVel.addScaledVector(dir, mag * 1.4);
        }
      }

      triggerBubbleRipple(dst.entry);
    });
  }

  function triggerShockwave() {
    const center = new THREE.Vector3(0, 0, 0);
    spawnShockRing();

    bubblePhysics.forEach((bp) => {
      triggerBubbleRipple(bp.entry);
      if (!bp.isDynamic) return;

      const pos = bp.entry.group.position;
      const dir = pos.clone().sub(center);
      if (dir.lengthSq() > 1e-5) dir.normalize();
      else dir.set(1, 0.2, 0).normalize();

      const tangent = new THREE.Vector3(-dir.z, 0.35, dir.x).normalize();
      const ix = dir.x * 11.5 + tangent.x * 8.5;
      const iy = dir.y * 7.5 + (Math.random() - 0.5) * 7.0;
      const iz = dir.z * 11.5 + tangent.z * 8.5;

      if (rapierReady && bp.body) {
        bp.body.applyImpulse({ x: ix, y: iy, z: iz }, true);
      } else {
        bp.fallbackVel.add(new THREE.Vector3(ix, iy, iz).multiplyScalar(0.55));
      }
    });

    for (let i = 0; i < tokenBodies.length; i++) {
      const tb = tokenBodies[i];
      if (rapierReady && tb.rb) {
        const p = tb.rb.translation();
        const radial = new THREE.Vector3(p.x, p.y, p.z);
        if (radial.lengthSq() > 1e-5) radial.normalize();
        else radial.set(1, 0, 0);
        const swirl = new THREE.Vector3(-radial.z, 0, radial.x);
        tb.rb.applyImpulse(
          {
            x: radial.x * 2.4 + swirl.x * 1.9,
            y: (Math.random() - 0.5) * 2.0,
            z: radial.z * 2.4 + swirl.z * 1.9,
          },
          true,
        );
      } else {
        const radial = tb.pos.clone().normalize();
        const swirl = new THREE.Vector3(-radial.z, 0, radial.x);
        tb.vel.addScaledVector(radial, 6.2).addScaledVector(swirl, 5.0);
      }
    }

    for (const probe of activeProbes) {
      const p = probe.pos;
      const radial = p.clone();
      if (radial.lengthSq() > 1e-5) radial.normalize();
      else radial.set(0, 1, 0);
      if (rapierReady && probe.rb) {
        probe.rb.applyImpulse(
          { x: radial.x * 8.0, y: radial.y * 8.0, z: radial.z * 8.0 },
          true,
        );
      } else {
        probe.vel.addScaledVector(radial, 8.0);
      }
    }
  }

  /* ==========================================================================
     6. STEP PHYSICS SIMULATION
     ========================================================================== */
  const tokMat4 = new THREE.Matrix4();
  const tokQuat = new THREE.Quaternion();
  const tokPos = new THREE.Vector3();
  const tokScale = new THREE.Vector3();
  const tokEuler = new THREE.Euler();
  const tmpVecA = new THREE.Vector3();
  const tmpVecB = new THREE.Vector3();
  const tmpPrevProbePos = new THREE.Vector3();
  const tmpSeg = new THREE.Vector3();
  const tmpSegClosest = new THREE.Vector3();

  function stepPhysics(dt, elapsed) {
    const safeDt = clamp(dt || 0.016, 0.001, 0.05);

    if (rapierReady && world) {
      // 6.1 Hookean spring tether for dynamic bubbles (CRITICAL: resetForces first!)
      bubblePhysics.forEach((bp) => {
        if (!bp.isDynamic || !bp.body) return;
        const p = bp.body.translation();
        const tx = bp.anchor.x + Math.sin(elapsed * 0.55 + bp.seed) * 0.24;
        const ty = bp.anchor.y + Math.cos(elapsed * 0.72 + bp.seed) * 0.28;
        const tz = bp.anchor.z + Math.sin(elapsed * 0.45 + bp.seed * 1.3) * 0.22;
        const k = 14.5;

        bp.body.resetForces(true);
        bp.body.addForce(
          { x: (tx - p.x) * k, y: (ty - p.y) * k, z: (tz - p.z) * k },
          true,
        );
      });

      // 6.2 Gentle orbital centripetal swirl for 72 token crystals (planetary belt r = 6.5..24.5)
      for (let i = 0; i < tokenBodies.length; i++) {
        const rb = tokenBodies[i].rb;
        if (!rb) continue;
        const p = rb.translation();
        const horizDist = Math.hypot(p.x, p.z) || 1;
        const radialPull = horizDist > 24.5 ? -0.68 : horizDist < 6.5 ? 0.78 : -0.05;

        rb.resetForces(true);
        rb.addForce(
          {
            x: (p.x / horizDist) * radialPull - (p.z / horizDist) * 0.12,
            y: -p.y * 0.035,
            z: (p.z / horizDist) * radialPull + (p.x / horizDist) * 0.12,
          },
          true,
        );
      }

      // 6.3 Ensure probes never retain stale accumulated forces
      for (let i = 0; i < activeProbes.length; i++) {
        const rb = activeProbes[i].rb;
        if (rb) rb.resetForces(true);
      }

      world.step();

      // Sync bubble meshes from Rapier
      bubblePhysics.forEach((bp) => {
        if (bp.isDynamic && bp.body) {
          const p = bp.body.translation();
          bp.entry.group.position.set(p.x, p.y, p.z);
        }
      });

      // Sync 72 token crystal instances from Rapier
      for (let i = 0; i < tokenBodies.length; i++) {
        const tb = tokenBodies[i];
        const p = tb.rb.translation();
        const r = tb.rb.rotation();
        tb.pos.set(p.x, p.y, p.z);
        tokPos.set(p.x, p.y, p.z);
        tokQuat.set(r.x, r.y, r.z, r.w);
        tokScale.setScalar(tb.scale);
        tokMat4.compose(tokPos, tokQuat, tokScale);
        tokenMesh.setMatrixAt(i, tokMat4);
      }
      tokenMesh.instanceMatrix.needsUpdate = true;
    } else {
      // Pure kinematic fallback if WASM is unavailable
      const k = 16.0;
      const damp = Math.exp(-safeDt * 4.5);

      bubblePhysics.forEach((bp) => {
        if (!bp.isDynamic) return;
        bp.fallbackVel.addScaledVector(bp.fallbackOffset, -k * safeDt);
        bp.fallbackVel.multiplyScalar(damp);
        bp.fallbackOffset.addScaledVector(bp.fallbackVel, safeDt);

        bp.entry.group.position.set(
          bp.anchor.x + Math.sin(elapsed * 0.55 + bp.seed) * 0.24 + bp.fallbackOffset.x,
          bp.anchor.y + Math.cos(elapsed * 0.72 + bp.seed) * 0.28 + bp.fallbackOffset.y,
          bp.anchor.z + Math.sin(elapsed * 0.45 + bp.seed * 1.3) * 0.22 + bp.fallbackOffset.z,
        );
      });

      for (let i = 0; i < tokenBodies.length; i++) {
        const tb = tokenBodies[i];
        tb.angle += safeDt * 0.14;
        const targetX = Math.cos(tb.angle) * tb.radius;
        const targetY = tb.baseY + Math.sin(elapsed * 0.9 + tb.spinOffset) * 0.32;
        const targetZ = Math.sin(tb.angle) * tb.radius;

        tmpVecA.set(targetX, targetY, targetZ).sub(tb.pos);
        tb.vel.addScaledVector(tmpVecA, safeDt * 2.5);
        tb.vel.multiplyScalar(Math.exp(-safeDt * 1.8));
        tb.pos.addScaledVector(tb.vel, safeDt);

        tokEuler.set(elapsed * 0.75 + tb.spinOffset, elapsed * 0.5 + i * 0.2, 0);
        tokQuat.setFromEuler(tokEuler);
        tokScale.setScalar(tb.scale);
        tokMat4.compose(tb.pos, tokQuat, tokScale);
        tokenMesh.setMatrixAt(i, tokMat4);
      }
      tokenMesh.instanceMatrix.needsUpdate = true;
    }

    // 6.4 Update active kinetic probes (sync/fallback collision + trail + auto-despawn)
    for (let i = activeProbes.length - 1; i >= 0; i--) {
      const probe = activeProbes[i];
      probe.age += safeDt;
      if (probe.age >= PROBE_LIFETIME_SEC) {
        disposeProbe(probe);
        activeProbes.splice(i, 1);
        continue;
      }

      if (rapierReady && probe.rb) {
        tmpPrevProbePos.copy(probe.pos);
        const p = probe.rb.translation();
        const v = probe.rb.linvel();
        probe.pos.set(p.x, p.y, p.z);
        probe.vel.set(v.x, v.y, v.z);
      } else {
        tmpPrevProbePos.copy(probe.pos);
        probe.pos.addScaledVector(probe.vel, safeDt);
        probe.vel.multiplyScalar(Math.exp(-safeDt * 0.08));
      }

      // Check segment-to-bubble proximity so fast probes reliably ripple distant planets
      tmpSeg.copy(probe.pos).sub(tmpPrevProbePos);
      const segLenSq = tmpSeg.lengthSq();

      bubblePhysics.forEach((bp, nodeId) => {
        const prevHitAt = probe.hitCooldowns.get(nodeId) ?? -99;
        const bPos = bp.entry.group.position;
        if (segLenSq > 1e-6) {
          const tSeg = clamp(
            tmpVecA.copy(bPos).sub(tmpPrevProbePos).dot(tmpSeg) / segLenSq,
            0,
            1,
          );
          tmpSegClosest.copy(tmpPrevProbePos).addScaledVector(tmpSeg, tSeg);
        } else {
          tmpSegClosest.copy(probe.pos);
        }

        tmpVecA.copy(tmpSegClosest).sub(bPos);
        const dist = tmpVecA.length();
        const hitDist = bp.radius * 1.08 + PROBE_RADIUS + 0.24;

        if (dist <= hitDist) {
          if (probe.age - prevHitAt > 0.22) {
            probe.hitCooldowns.set(nodeId, probe.age);
            triggerBubbleRipple(bp.entry);

            if (!rapierReady) {
              const normal = dist > 1e-5 ? tmpVecA.divideScalar(dist) : new THREE.Vector3(0, 1, 0);
              const vn = probe.vel.dot(normal);
              if (vn < 0) {
                probe.vel.addScaledVector(normal, -1.92 * vn);
              }
              probe.pos.copy(bPos).addScaledVector(normal, hitDist + 0.02);
              if (bp.isDynamic) {
                bp.fallbackVel.addScaledVector(normal, -1.85);
              }
            }
          }
        }
      });

      // Fallback crystal scatter when probe passes through crystals
      if (!rapierReady) {
        for (let t = 0; t < tokenBodies.length; t++) {
          const tb = tokenBodies[t];
          tmpVecB.copy(tb.pos).sub(probe.pos);
          const d2 = tmpVecB.lengthSq();
          if (d2 < 1.6 && d2 > 1e-6) {
            tmpVecB.normalize();
            tb.vel.addScaledVector(tmpVecB, 7.5 * safeDt * 60 * 0.25);
          }
        }
      }

      probe.mesh.position.copy(probe.pos);

      // Shift trail buffer and write head
      const tp = probe.trailPositions;
      for (let j = (PROBE_TRAIL_POINTS - 1) * 3; j >= 3; j -= 3) {
        tp[j] = tp[j - 3];
        tp[j + 1] = tp[j - 2];
        tp[j + 2] = tp[j - 1];
      }
      tp[0] = probe.pos.x;
      tp[1] = probe.pos.y;
      tp[2] = probe.pos.z;
      probe.trailGeo.attributes.position.needsUpdate = true;

      // Smooth fade-out during the last 1.2s of lifetime
      const lifeRemaining = PROBE_LIFETIME_SEC - probe.age;
      const alpha = lifeRemaining < 1.2 ? clamp(lifeRemaining / 1.2, 0, 1) : 1;
      probe.coreMat.opacity = alpha;
      probe.haloMat.opacity = 0.48 * alpha;
      probe.trailMat.opacity = 0.85 * alpha;
    }

    // 6.5 Update expanding gravitational shockwave rings
    for (let i = shockRings.length - 1; i >= 0; i--) {
      const sr = shockRings[i];
      sr.age += safeDt;
      const t = sr.age / sr.duration;
      if (t >= 1) {
        scene.remove(sr.mesh);
        sr.mat.dispose();
        shockRings.splice(i, 1);
        continue;
      }
      const easeOut = 1 - Math.pow(1 - t, 3);
      const s = 2.6 + easeOut * 29.4;
      sr.mesh.scale.set(s, s, s);
      sr.mat.opacity = 0.58 * (1 - t);
    }
  }

  /* ==========================================================================
     7. CINEMATIC TRAVELING SPACECRAFT CAMERA SYSTEM
     ========================================================================== */
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.rotateSpeed = 0.85;
  controls.minDistance = 5.0;
  controls.maxDistance = 125.0;
  if (THREE.TOUCH) {
    controls.touches = {
      ONE: THREE.TOUCH.ROTATE,
      TWO: THREE.TOUCH.DOLLY_PAN,
    };
  }

  const baseFov = camera.fov || 48;
  let camMode = 'guided';
  let userOverride = false;
  let holdingNode = false;
  let rideProgress = 0.05;
  let settledTime = 0;
  let currentRoll = 0;

  // Curved arc flight state
  const arcFlight = {
    active: false,
    progress: 0,
    duration: 1.35,
    posCurve: new THREE.QuadraticBezierCurve3(),
    targetCurve: new THREE.QuadraticBezierCurve3(),
    endPos: new THREE.Vector3().copy(camera.position),
    endTarget: new THREE.Vector3().copy(controls.target),
  };

  // Manual thruster velocity state (WASD / QE + Shift warp boost)
  const thrusterVel = new THREE.Vector3();
  const fwdVec = new THREE.Vector3();
  const rightVec = new THREE.Vector3();
  const desiredDir = new THREE.Vector3();
  const desiredVel = new THREE.Vector3();
  const tmpRidePt = new THREE.Vector3();
  const tmpRideLook = new THREE.Vector3();
  const tmpRideTan = new THREE.Vector3();
  const tmpRideSide = new THREE.Vector3();
  const tmpRideCamGoal = new THREE.Vector3();
  const tmpBreathPos = new THREE.Vector3();
  const tmpOverviewPos = new THREE.Vector3();
  const tmpOverviewTarget = new THREE.Vector3(1.5, 1.0, 1.5);
  const WORLD_UP = new THREE.Vector3(0, 1, 0);

  // Yield control gracefully when the user drags during guided, ride, or overview
  controls.addEventListener('start', () => {
    holdingNode = false;
    if (camMode === 'guided' || camMode === 'ride' || camMode === 'overview') {
      userOverride = true;
      arcFlight.active = false;
    }
  });

  /**
   * Builds a 3-point quadratic arc from camera.position -> goalPos that
   * gently bows away from the central Core (0,0,0) so the spacecraft never
   * cuts straight through the center sphere.
   */
  function startArcFlight(goalPos, goalTarget) {
    const startPos = camera.position.clone();
    const startTarget = controls.target.clone();
    const chord = goalPos.clone().sub(startPos);
    const chordLen = chord.length();

    if (chordLen < 0.08) {
      arcFlight.active = false;
      arcFlight.endPos.copy(goalPos);
      arcFlight.endTarget.copy(goalTarget);
      controls.target.copy(goalTarget);
      return;
    }

    const mid = startPos.clone().add(goalPos).multiplyScalar(0.5);

    // Closest point on straight segment to origin (Core at 0,0,0)
    const segLenSq = chord.lengthSq();
    const tClosest = segLenSq > 1e-6 ? clamp(-startPos.dot(chord) / segLenSq, 0, 1) : 0.5;
    const closestPt = startPos.clone().addScaledVector(chord, tClosest);
    const closestDist = closestPt.length();

    // Determine outward radial bow direction away from Core
    let bowDir;
    if (closestDist < CORE_SAFE_RADIUS) {
      if (closestPt.lengthSq() > 0.09) {
        bowDir = closestPt.clone().normalize();
      } else {
        bowDir = new THREE.Vector3().crossVectors(chord, new THREE.Vector3(0, 1, 0));
        if (bowDir.lengthSq() < 1e-4) bowDir.set(1, 0, 0);
        bowDir.normalize();
      }
      // Slight upward preference so the spacecraft arcs gracefully over the Core
      bowDir.y += 0.32;
      bowDir.normalize();
    } else {
      bowDir = mid.lengthSq() > 0.25 ? mid.clone().normalize() : new THREE.Vector3(0, 0.5, 1).normalize();
      bowDir.y += 0.16;
      bowDir.normalize();
    }

    // Ensure midpoint of the quadratic curve clears CORE_SAFE_RADIUS
    let bowAmount = clamp(chordLen * 0.24, 1.8, 7.5);
    if (closestDist < CORE_SAFE_RADIUS) {
      bowAmount = Math.max(bowAmount, (CORE_SAFE_RADIUS - closestDist) + 2.6);
    }

    // For QuadraticBezierCurve3, point at t=0.5 is 0.5*mid + 0.5*ctrl,
    // so displacing ctrl by 2 * bowAmount achieves bowAmount at t=0.5.
    const posCtrl = mid.clone().addScaledVector(bowDir, bowAmount * 2.0);
    // Iteratively ensure sample points along the curve stay outside CORE_SAFE_RADIUS
    const testCurve = new THREE.QuadraticBezierCurve3(startPos, posCtrl, goalPos.clone());
    const sample = new THREE.Vector3();
    for (let s = 1; s <= 5; s++) {
      testCurve.getPoint(s / 6, sample);
      const d = sample.length();
      if (d < CORE_SAFE_RADIUS) {
        const pushOut = d > 1e-4 ? sample.clone().normalize() : bowDir;
        posCtrl.addScaledVector(pushOut, (CORE_SAFE_RADIUS - d) * 2.1);
      }
    }

    const targetMid = startTarget.clone().add(goalTarget).multiplyScalar(0.5);
    const targetCtrl = targetMid.clone().addScaledVector(bowDir, Math.min(bowAmount * 0.42, 2.2));

    arcFlight.posCurve.v0.copy(startPos);
    arcFlight.posCurve.v1.copy(posCtrl);
    arcFlight.posCurve.v2.copy(goalPos);

    arcFlight.targetCurve.v0.copy(startTarget);
    arcFlight.targetCurve.v1.copy(targetCtrl);
    arcFlight.targetCurve.v2.copy(goalTarget);

    arcFlight.endPos.copy(goalPos);
    arcFlight.endTarget.copy(goalTarget);
    arcFlight.progress = 0;
    arcFlight.duration = clamp(0.85 + chordLen * 0.032, 0.95, 2.05);
    arcFlight.active = true;
    settledTime = 0;
  }

  function setCamMode(mode) {
    if (!['guided', 'ride', 'overview', 'free'].includes(mode)) return;
    camMode = mode;
    userOverride = false;
    holdingNode = false;
    if (mode === 'free' || mode === 'overview') {
      arcFlight.active = false;
    } else if (mode === 'ride') {
      arcFlight.active = false;
      rideProgress = 0.04;
    }
  }

  function flyToStep(step, opts = {}) {
    if (!step) return;
    const hudCollapsed = Boolean(opts.hudCollapsed);
    userOverride = false;
    holdingNode = false;

    if (camMode === 'free') return;

    if (camMode === 'overview') {
      arcFlight.active = false;
      return;
    }

    if (camMode === 'ride') {
      arcFlight.active = false;
      rideProgress = 0.04;
      return;
    }

    // Guided mode: curved arc flight with smart two-planet & span-aware framing
    let list =
      Array.isArray(step.focus) && step.focus.length
        ? step.focus
        : null;

    if (!list && Array.isArray(step.activeEdges) && step.activeEdges.length) {
      const edge = flowEdgeEntries.get(step.activeEdges[0])?.edge;
      if (edge) list = [edge.from, edge.to];
    }
    if (!list && Array.isArray(step.activeNodes) && step.activeNodes.length) {
      list = step.activeNodes;
    }
    if (!list) list = ['core'];

    const focusBodies = [];
    for (const id of list) {
      const bp = bubblePhysics.get(id);
      if (bp) focusBodies.push(bp);
    }

    const centroid = new THREE.Vector3();
    let maxRadius = 1.8;
    if (focusBodies.length > 0) {
      maxRadius = 0;
      for (const bp of focusBodies) {
        centroid.add(bp.anchor);
        if (bp.radius > maxRadius) maxRadius = bp.radius;
      }
      centroid.divideScalar(focusBodies.length);
    }

    let span = 0;
    if (focusBodies.length >= 2) {
      for (let i = 0; i < focusBodies.length; i++) {
        for (let j = i + 1; j < focusBodies.length; j++) {
          const d = focusBodies[i].anchor.distanceTo(focusBodies[j].anchor);
          if (d > span) span = d;
        }
      }
    }

    const portraitPullback = portraitPullbackFactor(camera);
    const noSideDrawer = hudCollapsed || isMobileViewport();

    const off = Array.isArray(step.camOffset) ? step.camOffset : [3.2, 2.8, 15.0];
    const offVec = new THREE.Vector3(off[0], off[1], off[2]);
    let offLen = offVec.length();
    const offDir =
      offLen > 1e-4
        ? offVec.clone().divideScalar(offLen)
        : new THREE.Vector3(0.2, 0.18, 0.96).normalize();

    if (focusBodies.length >= 2 && span > 0.1) {
      // Pull back proportionally to actual 3D separation so both planets
      // and the entire connecting conduit fit comfortably in view.
      const vFovHalfRad = THREE.MathUtils.degToRad((camera.fov || 48) * 0.5);
      const aspect = clamp(camera.aspect || 1.6, 0.35, 2.2);
      const tanHalfV = Math.tan(vFovHalfRad);
      const tanHalfH = tanHalfV * aspect * (noSideDrawer ? 0.86 : 0.72);
      const fitTan = Math.min(tanHalfV * 0.86, tanHalfH);
      const halfExtent = span * 0.5 + maxRadius * 1.65 + 2.4;
      const minFitDist = halfExtent / Math.max(fitTan, 0.19);
      offLen = Math.max(
        offLen * portraitPullback,
        minFitDist,
        (span * 1.35 + maxRadius * 3.0) * (1 + (portraitPullback - 1) * 0.6),
      );
    } else if (offLen > 18) {
      // Wide panoramic step (e.g., final overview)
      offLen = Math.max(offLen * 1.45, 34.0) * portraitPullback;
    } else {
      // Single-planet close-up
      offLen = Math.max(offLen, maxRadius * 3.1 + 2.8) * portraitPullback;
    }

    const scaledOffset = offDir.multiplyScalar(offLen);

    // Shift controls.target slightly right (in camera space) when the right
    // inspector drawer is open on desktop so it never covers the destination planet.
    const lookDir = scaledOffset.clone().negate().normalize();
    const camRight = new THREE.Vector3().crossVectors(lookDir, WORLD_UP);
    if (camRight.lengthSq() < 1e-4) camRight.set(1, 0, 0);
    camRight.normalize();

    const drawerShift = noSideDrawer ? 0 : clamp(offLen * 0.105, 1.15, 3.2);
    const portraitYBias =
      portraitPullback > 1.0 ? -(portraitPullback - 1.0) * (hudCollapsed ? 0.35 : 1.15) : 0;

    const goalTarget = centroid
      .clone()
      .addScaledVector(camRight, drawerShift)
      .add(new THREE.Vector3(0, -0.3 + portraitYBias, 0));
    const goalPos = centroid
      .clone()
      .add(scaledOffset)
      .addScaledVector(camRight, drawerShift * 0.55);

    if (goalPos.length() < CORE_SAFE_RADIUS) {
      const safeDir =
        goalPos.lengthSq() > 1e-4
          ? goalPos.clone().normalize()
          : new THREE.Vector3(0.2, 0.2, 1).normalize();
      goalPos.copy(safeDir).multiplyScalar(CORE_SAFE_RADIUS);
    }

    startArcFlight(goalPos, goalTarget);
  }

  function flyToNode(nodeId, opts = {}) {
    const bp = bubblePhysics.get(nodeId);
    if (!bp) return;

    userOverride = false;
    holdingNode = true;
    const hudCollapsed = Boolean(opts.hudCollapsed);
    const noSideDrawer = hudCollapsed || isMobileViewport();
    const portraitPullback = portraitPullbackFactor(camera);
    const pos = bp.entry.group.position.clone();
    const dir =
      pos.lengthSq() > 0.1
        ? pos.clone().normalize()
        : new THREE.Vector3(0.25, 0.2, 1).normalize();
    const dist = (bp.radius * 3.1 + 3.2) * portraitPullback;

    const rawOffset = dir
      .clone()
      .multiplyScalar(dist * 0.55)
      .add(
        new THREE.Vector3(
          1.2 * portraitPullback,
          1.3 * portraitPullback,
          dist * 0.88,
        ),
      );
    const lookDir = rawOffset.clone().negate().normalize();
    const camRight = new THREE.Vector3().crossVectors(lookDir, WORLD_UP);
    if (camRight.lengthSq() < 1e-4) camRight.set(1, 0, 0);
    camRight.normalize();

    const drawerShift = noSideDrawer ? 0 : clamp(rawOffset.length() * 0.085, 0.85, 1.8);

    const goalTarget = pos.clone().addScaledVector(camRight, drawerShift * 0.55);
    const goalPos = pos
      .clone()
      .add(rawOffset)
      .addScaledVector(camRight, drawerShift * 0.4);

    if (goalPos.length() < CORE_SAFE_RADIUS) {
      goalPos.normalize().multiplyScalar(CORE_SAFE_RADIUS);
    }

    triggerBubbleRipple(bp.entry);
    if (bp.isDynamic) {
      if (rapierReady && bp.body) {
        bp.body.applyImpulse({ x: 0, y: 1.6, z: 0 }, true);
      } else {
        bp.fallbackVel.y += 1.6;
      }
    }

    startArcFlight(goalPos, goalTarget);
  }

  function hasKey(keysHeld, k) {
    if (!keysHeld) return false;
    if (typeof keysHeld.has === 'function') return keysHeld.has(k);
    if (Array.isArray(keysHeld)) return keysHeld.includes(k);
    return Boolean(keysHeld[k]);
  }

  function updateCamera(dt, elapsed, params = {}) {
    const safeDt = clamp(dt || 0.016, 0.001, 0.05);
    const { step = null, keysHeld = null } = params;

    // 7.1 Manual WASD/QE + Shift warp boost thrusters
    const moveW = hasKey(keysHeld, 'w');
    const moveS = hasKey(keysHeld, 's');
    const moveA = hasKey(keysHeld, 'a');
    const moveD = hasKey(keysHeld, 'd');
    const moveE = hasKey(keysHeld, 'e');
    const moveQ = hasKey(keysHeld, 'q');
    const warpBoost = hasKey(keysHeld, 'shift');
    const moving = moveW || moveS || moveA || moveD || moveE || moveQ;

    if (moving) {
      userOverride = true;
      holdingNode = false;
      arcFlight.active = false;
    }

    camera.getWorldDirection(fwdVec).normalize();
    rightVec.crossVectors(fwdVec, camera.up).normalize();
    desiredDir.set(0, 0, 0);
    if (moveW) desiredDir.add(fwdVec);
    if (moveS) desiredDir.sub(fwdVec);
    if (moveD) desiredDir.add(rightVec);
    if (moveA) desiredDir.sub(rightVec);
    if (moveE) desiredDir.y += 1;
    if (moveQ) desiredDir.y -= 1;

    if (desiredDir.lengthSq() > 1e-6) {
      desiredDir.normalize();
      const topSpeed = warpBoost ? 42.0 : 20.0;
      desiredVel.copy(desiredDir).multiplyScalar(topSpeed);
      const accel = 1 - Math.exp(-safeDt * 8.0);
      thrusterVel.lerp(desiredVel, accel);
    } else {
      const decel = Math.exp(-safeDt * 5.8);
      thrusterVel.multiplyScalar(decel);
    }

    if (thrusterVel.lengthSq() > 1e-5) {
      camera.position.addScaledVector(thrusterVel, safeDt);
      controls.target.addScaledVector(thrusterVel, safeDt);
    }

    // Subtle warp FOV kick when boosting with Shift
    const targetFov = moving && warpBoost ? baseFov + 7.5 : baseFov;
    if (Math.abs(camera.fov - targetFov) > 0.04) {
      camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1 - Math.exp(-safeDt * 7.0));
      camera.updateProjectionMatrix();
    }

    // 7.2 Automated camera choreography (when user is not overriding)
    let targetRoll = 0;

    if (arcFlight.active) {
      arcFlight.progress = Math.min(1, arcFlight.progress + safeDt / arcFlight.duration);
      const eased = smootherstep(arcFlight.progress);
      arcFlight.posCurve.getPoint(eased, camera.position);
      arcFlight.targetCurve.getPoint(eased, controls.target);

      // Gentle banking roll during mid-turn
      targetRoll = Math.sin(arcFlight.progress * Math.PI) * 0.032;

      if (arcFlight.progress >= 1) {
        arcFlight.active = false;
        settledTime = 0;
      }
    } else if (!userOverride) {
      if (holdingNode || camMode === 'guided') {
        // Subtle spacecraft parallax breathing when settled at destination
        settledTime += safeDt;
        const breathFade = clamp(settledTime / 1.0, 0, 1);
        tmpBreathPos.set(
          arcFlight.endPos.x + Math.sin(elapsed * 0.52) * 0.16 * breathFade,
          arcFlight.endPos.y + Math.cos(elapsed * 0.41) * 0.11 * breathFade,
          arcFlight.endPos.z + Math.sin(elapsed * 0.35) * 0.12 * breathFade,
        );
        const ease = 1 - Math.exp(-safeDt * 2.2);
        camera.position.lerp(tmpBreathPos, ease);
        controls.target.lerp(arcFlight.endTarget, ease);
        targetRoll = Math.sin(elapsed * 0.45) * 0.008 * breathFade;
      } else if (camMode === 'ride') {
        const edgeId = step?.activeEdges?.[0];
        const edgeEntry = edgeId ? flowEdgeEntries.get(edgeId) : null;
        const ridePullback = 1.0 + (portraitPullbackFactor(camera) - 1.0) * 0.75;

        if (edgeEntry?.curve) {
          rideProgress += safeDt * 0.18;
          if (rideProgress > 0.96) rideProgress = 0.04;

          edgeEntry.curve.getPoint(rideProgress, tmpRidePt);
          edgeEntry.curve.getTangent(rideProgress, tmpRideTan).normalize();

          const lookT = Math.min(1, rideProgress + 0.18);
          edgeEntry.curve.getPoint(lookT, tmpRideLook);

          tmpRideSide.crossVectors(tmpRideTan, WORLD_UP);
          if (tmpRideSide.lengthSq() < 1e-4) tmpRideSide.set(1, 0, 0);
          tmpRideSide.normalize();

          tmpRideCamGoal
            .copy(tmpRidePt)
            .addScaledVector(tmpRideTan, -4.6 * ridePullback)
            .addScaledVector(tmpRideSide, 3.0 * ridePullback)
            .add(new THREE.Vector3(0, 2.4 * ridePullback, 0));

          // Keep chase camera safely outside the central LLM Core star
          if (tmpRideCamGoal.length() < CORE_SAFE_RADIUS) {
            tmpRideCamGoal.normalize().multiplyScalar(CORE_SAFE_RADIUS);
          }

          const posEase = 1 - Math.exp(-safeDt * 4.2);
          const lookEase = 1 - Math.exp(-safeDt * 5.5);
          camera.position.lerp(tmpRideCamGoal, posEase);
          controls.target.lerp(tmpRideLook, lookEase);
          targetRoll = Math.sin(elapsed * 0.8) * 0.018;
        } else {
          // Graceful hover if current step has no active edge
          const fallbackTarget = new THREE.Vector3(0, 0, 0);
          const fallbackPos = new THREE.Vector3(
            14.0 * ridePullback,
            7.5 * ridePullback,
            22.0 * ridePullback,
          );
          const ease = 1 - Math.exp(-safeDt * 2.8);
          camera.position.lerp(fallbackPos, ease);
          controls.target.lerp(fallbackTarget, ease);
        }
      } else if (camMode === 'overview') {
        const orbitAngle = elapsed * 0.075;
        const overviewPullback = clamp(portraitPullbackFactor(camera), 1.0, 1.65);
        const overviewRadius = 44.0 * overviewPullback;
        const overviewHeight = 18.0 + (overviewPullback - 1.0) * 7.5;
        tmpOverviewPos.set(
          tmpOverviewTarget.x + Math.sin(orbitAngle) * overviewRadius,
          overviewHeight + Math.sin(elapsed * 0.22) * 2.2,
          tmpOverviewTarget.z + Math.cos(orbitAngle) * overviewRadius,
        );
        const ease = 1 - Math.exp(-safeDt * 2.4);
        camera.position.lerp(tmpOverviewPos, ease);
        controls.target.lerp(tmpOverviewTarget, ease);
        targetRoll = 0.01;
      }
    }

    controls.update();

    // Apply subtle cockpit roll after OrbitControls.update() so OrbitControls
    // never accumulates spherical drift, decaying smoothly to 0 in manual control.
    currentRoll = THREE.MathUtils.lerp(
      currentRoll,
      userOverride || camMode === 'free' ? 0 : targetRoll,
      1 - Math.exp(-safeDt * 5.0),
    );
    if (Math.abs(currentRoll) > 1e-4) {
      camera.rotateZ(currentRoll);
    }
  }

  /* ==========================================================================
     8. STATS & EXPORTED API
     ========================================================================== */
  function getStats() {
    const bodyCount =
      rapierReady && world
        ? world.bodies.len()
        : bubblePhysics.size + TOKEN_CRYSTAL_COUNT + activeProbes.length;
    return {
      bodyCount,
      rapierReady,
      activeProbes: activeProbes.length,
    };
  }

  return {
    controls,
    rapierReady,
    getStats,
    stepPhysics,
    updateCamera,
    setCamMode,
    flyToStep,
    flyToNode,
    applyStepImpulse,
    triggerShockwave,
    launchProbe,
  };
}
