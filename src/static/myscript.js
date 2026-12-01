import * as THREE from 'https://cdn.skypack.dev/three@0.132.2';
import { OBJLoader } from 'https://cdn.skypack.dev/three@0.132.2/examples/jsm/loaders/OBJLoader';
import { OrbitControls  } from 'https://cdn.skypack.dev/three@0.132.2/examples/jsm/controls/OrbitControls';

function create3DEnvironment() {
  let scene = new THREE.Scene();
  let camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
  let renderer = new THREE.WebGLRenderer();
  let controls = new OrbitControls(camera, renderer.domElement);

  camera.position.z = 150;
  camera.position.y -= 300;

  renderer.setSize(window.innerWidth, window.innerHeight);
  document.body.appendChild(renderer.domElement);

  controls.enableDamping = true;
  controls.dampingFactor = 0.25;
  controls.enableZoom = true;

  let keyLight = new THREE.DirectionalLight(new THREE.Color('hsl(30, 100%, 75%)'), 1.0);
  keyLight.position.set(-100, 0, 100);
  let fillLight = new THREE.DirectionalLight(new THREE.Color('hsl(240, 100%, 75%)'), 0.75);
  fillLight.position.set(100, 0, 100);
  let backLight = new THREE.DirectionalLight(0xffffff, 1.0);
  backLight.position.set(100, 0, -100).normalize();

  scene.add(keyLight);
  scene.add(fillLight);
  scene.add(backLight);

  return { scene, camera, controls, renderer };
}

function changeModel(path, scene, objLoader) {
  const oldObject = scene.getObjectByName("obj");

  if (oldObject) {
    scene.remove(oldObject);
  }
  objLoader.load(path, function (object) {
    object.name = "obj";
    scene.add(object);
  });
}

function animate(scene, camera, controls, renderer) {
  requestAnimationFrame(() => animate(scene, camera, controls, renderer));
  controls.update();
  renderer.render(scene, camera);
}

let objLoader = new OBJLoader();

let gt_obj = create3DEnvironment();
let predicted_obj = create3DEnvironment();

changeModel('/static/training_2_gt_mask.obj', gt_obj.scene, objLoader);
changeModel('/static/training_2_pred_mask.obj', predicted_obj.scene, objLoader);

predicted_obj.camera.position.x = 750;
predicted_obj.camera.position.y = 1100;
predicted_obj.camera.position.z = 900;

gt_obj.scene.background = new THREE.Color(0x404040);

animate(gt_obj.scene, gt_obj.camera, gt_obj.controls, gt_obj.renderer);
animate(predicted_obj.scene, predicted_obj.camera, predicted_obj.controls, predicted_obj.renderer);




let use_3d = false;
window.toggle_3d = function(_input){
    if(use_3d){
        use_3d = false;
        document.getElementById("toggle-3d-btn").innerHTML = "3D Off"
        document.getElementById("toggle-3d-btn").style.backgroundColor = "lightblue"
    }
    else{
        use_3d = true;
        document.getElementById("toggle-3d-btn").innerHTML = "3D On"
        document.getElementById("toggle-3d-btn").style.backgroundColor = "blue"
    }
}


let submitted = false;
window.submitCheck = function(_input) {

    const fileInput = document.getElementById("file-upload");

    const files = fileInput.files;
    if (files.length === 0) {
        alert("No Folder Selected.");
    }
    else if (submitted === true){
        alert("Currently processing input.");
    }
    else {
        submitted = true;
        let toggle = use_3d;
        const header_text =  document.getElementById("output-box-header").innerHTML;
        document.getElementById("output-box-header").innerHTML = "Processing...";
        const button_color = document.getElementById("upload-btn").style.backgroundColor;
        document.getElementById("upload-btn").style.backgroundColor = "lightblue";

        const formData = new FormData();
        for (let i = 0; i < files.length; i++)
            formData.append('files', files[i]);
        if (toggle){
            formData.append('use_3d', true);
        }
        else{
            formData.append('use_3d', false);
        }
        fetch("/model" , {
            method: "POST",
            body: formData,
        })
        .then(response => response.json())
        .then(result => {
                document.getElementById("output-image").src = result.image_url;
                changeModel(result.gt_url, gt_obj.scene, objLoader);
                if (toggle){
                    changeModel(result.pred_url, predicted_obj.scene, objLoader);
                }
                document.getElementById("output-box-header").innerHTML = header_text;
                document.getElementById("upload-btn").style.backgroundColor = button_color;
                submitted = false;
                fileInput.value ='';
        })
    }
}

