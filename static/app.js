function toast(title, msg){
  const el = document.getElementById("toast");
  if(!el) return;
  el.querySelector(".t-title").textContent = title;
  el.querySelector(".t-msg").textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2600);
}

function clearInputs(){
  document.querySelectorAll('input[type="number"]').forEach(i=>{
    i.value = "";
    i.classList.remove("invalid");
  });
  toast("Form dikosongkan", "Semua nilai input sudah dihapus.");
}

function validateForm(){
  let ok = true;
  document.querySelectorAll('input[type="number"]').forEach(i=>{
    const v = i.value.trim();
    if(v === "" || Number.isNaN(Number(v))){
      i.classList.add("invalid");
      ok = false;
    }else{
      i.classList.remove("invalid");
    }
  });
  if(!ok){
    toast("Input belum lengkap", "Isi semua field dengan angka (gunakan titik untuk desimal).");
  }
  return ok;
}

function loadingState(on){
  const btn = document.getElementById("btnPredict");
  if(!btn) return;
  if(on){
    btn.dataset.text = btn.textContent;
    btn.textContent = "Memproses...";
    btn.disabled = true;
    btn.style.opacity = ".85";
    btn.style.cursor = "not-allowed";
  }else{
    btn.textContent = btn.dataset.text || "Prediksi";
    btn.disabled = false;
    btn.style.opacity = "1";
    btn.style.cursor = "pointer";
  }
}

window.addEventListener("DOMContentLoaded", ()=>{
  const form = document.getElementById("predictForm");
  if(form){
    form.addEventListener("submit", (e)=>{
      if(!validateForm()){
        e.preventDefault();
        return;
      }
      loadingState(true);
      // biarkan submit berjalan
    });
  }

  const btnClear = document.getElementById("btnClear");
  if(btnClear){
    btnClear.addEventListener("click", clearInputs);
  }

  const btnReset = document.getElementById("btnReset");
  if(btnReset){
    btnReset.addEventListener("click", ()=>{
      // reset HTML form (kembali ke value default)
      const f = document.getElementById("predictForm");
      if(f) f.reset();
      // hapus highlight invalid
      document.querySelectorAll('input[type="number"]').forEach(i=> i.classList.remove("invalid"));
      toast("Form di-reset", "Nilai kembali ke kondisi awal.");
    });
  }
});
